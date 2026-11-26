"""The reference for `zonos3-mini parity` and the product's checks: Zyphra's own plain-PyTorch
reference (`zonos3.reference`, github.com/Zyphra/ZONOS3-Mini, cloned at the pinned commit) in f32
on the CPU, the request planned and generated as `zonos3.reference.synth` does, then every stage
recomputed with its intermediates captured.

    python -I dump.py <zonos3 source dir> <checkpoint dir> <cases.json> <goldens dir>

The source directory is the clone's `model/src`; the checkpoint directory holds the files of
Zyphra/ZONOS3-Mini the product's `fetch-checkpoint.sh` downloads, at their paths in the repository
(the reference's `hf://` locations are read from there). `cases.json` maps each case to a v2
GenerateRequest (`zonos3.tts.plan.GENERATE_DEFAULTS`, text normalization off) whose speaker comes
from a default voice of `gguf/voices`: `{"voice": "<language>/<name>", "speaker": "codes" |
"embedding" | "clip", ...request fields}` (`codes`: its shipped reference codes; `embedding`: its
shipped embedding; `clip`: its WAV through the MECT speaker encoder). Each case's tensors go into
`<goldens dir>/golden_f32_<case>.safetensors` (f32 unless noted; N = prompt rows + generated rows
− 1, the rows the LM reads):

    case                [B] u8          the case's JSON (UTF-8)
    prompt              [P,11] i64      the prompt's rows: 10 audio columns, then the text column
    speaker.row         [1] i64         the row the speaker embedding replaces (-1: none)
    speaker.embedding   [192]           with a speaker row: its embedding
    condition.row       [1] i64         the first condition row (-1: none)
    condition.buckets   [3] i64         with condition rows: their bucket ids
    clip                [S]             `clip` cases: the voice's 44.1 kHz samples
    mect.fbank          [T,80]          `clip` cases: their Kaldi fbank (16 kHz), before the CMN
    mect.embedding      [192]           `clip` cases: the MECT embedding
    rows                [G,11] i64      the generated rows, the one that ends the take included
    eos                 [1] i64         the generated rows' aligned end-of-audio frame (-1: none)
    lm.emb_norm         [N,1024]        the summed embeddings, rows replaced, RMS-normed
    lm.attn_out.{l}     [N,1024]        layer l's token mixer output (a Full AttnRes source)
    lm.ffn_out.{l}      [N,1024]        layer l's feed-forward output (a Full AttnRes source)
    lm.router.{l}       [N,64]          MoE layer l's router logits
    lm.choices.{l}      [N,2] i64       its experts of each row (`topk(logits − bias)`), likeliest
                                        first
    lm.out_norm         [N,1024]        the final route, normed
    lm.logits           [N,10,4098]     softcapped logits
    twin.prompt         [Q,11] i64      speaker CFG: the twin's prompt
    twin.logits         [M,10,4098]     speaker CFG: the twin's logits over its prompt and the rows
    codec.codes         [F,10] i64      the take's frames undelayed: the silence prefill's, then
                                        the generated ones before the end of audio
    codec.latent        [F,1024]        the quantizer's latent (semantic head + residual codebooks)
    codec.stage.{s}     [R,C]           decoder stage s's output, rows after its patch (the next
                                        stage's input, or the head's)
    codec.head.{b}      [F*16,n_b+2]    head branch b's log-magnitudes and phases (n: 736, 2208)
    codec.audio         [F*2940]        the decoder's 44.1 kHz samples of the frames, whole
    laci.text           [2] i64         the prompt's text rows: their first, and their count T
    laci.readout        [G-1,2]         LACI's probe (the case language's alignment heads,
                                        `web/laci`) over the rows the LM reads after the prompt,
                                        one at a time: each row's argmax and centroid over the text
    laci.masked.readout [G-1,2]         the same with every probed head masked to the ACI window
                                        of its radius around text token T // 2
    laci.masked.logits  [G-1,10,4098]   the softcapped logits of those masked reads
    steering.logits     [G-1,10,4098]   cases with `controls`: the softcapped logits of the rows
                                        the LM reads after the prompt, one at a time, each with the
                                        hidden controls' deltas of its frame (the rest of the
                                        case's LM tensors are read without them; its speaker
                                        embedding is the one the raw controls moved)

`golden_f32_encode.safetensors` holds the clip encoder's (`zonos3.codec.codec_adapter.
MossAutoencoder`, its CUDA guard and bf16 autocast left out: the generator and its teacher in f32
on the CPU) of Willow's clip, lane by lane as its `IndependentBatcher` cuts them (300 frames, 150
of context, zero-padded); R_s = 4800 / 2^s, C_s the stage's outputs:

    encode.clip             [S]             the clip as `prepare_reference` gives it (44.1 kHz)
    encode.{l}.stage.{s}    [R_s,C_s]       lane l's stage s output
    encode.{l}.features     [999,160]       its teacher's input features
    encode.{l}.teacher      [999,1024]      the teacher's last layer
    encode.{l}.pooled       [300,1024]      that averaged onto the lane's frames
    encode.{l}.codes        [300,10] i64    the lane's codes, its context's frames included
    encode.codes            [F,10] i64      the clip's codes
    encode.shipped          [F,10] i64      the codes the checkpoint ships for the clip

`golden_f32_laci_replay.safetensors` holds the reference's own LACI replay fixtures (the clone's
`servers/ggml/tests/fixtures/laci-replay`, which its Python, C++ and browser servers replay), but
those with a duration target (the dub plugin's) or span steering:

    laci.replays            [B] u8      the fixtures' names, a JSON list
    laci.{name}.trace       [B] u8      the trace's JSON
    laci.{name}.expected    [B] u8      the session it gives, as `LaciSession` runs it
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

RELEASE = "hf://Zyphra/ZONOS3-Mini/"
REPLAYS = "servers/ggml/tests/fixtures/laci-replay"
LM_DIR = "lm/zonos3_mini"
TEXT_ROWS = "lm/zonos3_mini/text_rows/pause_tokens_s5000.pt"
VOICES = "gguf/voices"
GENERATOR = "autoencoder/generator.pt"
TEACHER = "autoencoder/teacher"
ENCODE_VOICE = "English/Willow_en-asrm_F_1"
SAMPLE_RATE = 44100
HOP = 2940
INTERNAL_HOP = 2944
LANE = 300
LANE_CONTEXT = 150
STEERING = "reference/assets/steering/studio_bundle_mect60k_x10.json"


def read_locally(checkpoint):
    """Points the reference's `hf://` locations at the checkpoint directory, before any module
    that imports `resolve_file` by name is loaded."""
    from zonos3.utils import release

    def local(path):
        path = str(path)
        return str(checkpoint / path[len(RELEASE) :]) if path.startswith(RELEASE) else path

    release.resolve_file = local
    release.resolve_dir_or_local = local


def load_lm(checkpoint):
    from zonos3.models.text_extra import TextExtraRows
    from zonos3.reference.lm import Zonos3LM

    lm = Zonos3LM.load(checkpoint / LM_DIR, device="cpu", dtype=torch.float32)
    return lm.append_text_rows(TextExtraRows.load(checkpoint / TEXT_ROWS))


def npy_base64(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode()


def speaker_request(case, checkpoint, assets, lm, out):
    """The case's request fields for its speaker, and the MECT tensors of a clip."""
    voice = checkpoint / VOICES / case["voice"]
    kind = case["speaker"]
    if kind == "codes":
        codes = np.load(f"{voice}.codes.npy")
        return {"speaker_mode": "reference", "speaker_reference_codes": codes.tolist()}
    if kind == "embedding":
        embedding = np.load(f"{voice}.embedding.npy")
        return {"speaker_mode": "embedding", "speaker_embedding_base64": npy_base64(embedding)}
    samples, rate = sf.read(f"{voice}.wav", dtype="float32")
    clip = torch.from_numpy(samples)
    encoder = assets.speaker_encoder(lm.config.speaker_embedding_codec, 192, torch.device("cpu"))
    with torch.inference_mode():
        prepared = encoder.prepare_input(clip, rate)
        out["mect.fbank"] = encoder.fbank(prepared[0])
        embedding = encoder(clip, rate)[0]
    out["clip"] = clip
    out["mect.embedding"] = embedding
    return {"speaker_mode": "embedding", "speaker_embedding_base64": npy_base64(embedding.numpy())}


def read_branch(lm, branch, rows, capture=None):
    """The LM's logits over a branch's prompt and the generated rows but the last, from row 0."""
    from zonos3.reference.lm import LMCache

    ids = torch.cat((branch.input_ids, torch.stack(rows[:-1]))).to(torch.int64)
    output = lm(
        ids,
        LMCache(),
        speaker_rows=branch.speaker_rows(),
        condition_rows=branch.condition_rows(),
        capture=capture,
    )
    return output.logits


def lm_tensors(lm, plan, rows, out):
    capture = {}
    read_branch(lm, plan.cond, rows, capture)
    out["lm.emb_norm"] = capture["emb_norm"]
    for layer in range(lm.config.n_layers):
        out[f"lm.attn_out.{layer}"] = capture[f"attn_out_{layer}"]
        out[f"lm.ffn_out.{layer}"] = capture[f"ffn_out_{layer}"]
        if f"router_logits_{layer}" in capture:
            logits = torch.from_numpy(capture[f"router_logits_{layer}"])
            router = lm.layers[layer].feed_forward.router
            biased = logits - router.balancing_biases.float()
            out[f"lm.router.{layer}"] = logits
            out[f"lm.choices.{layer}"] = torch.topk(biased, lm.config.moe_topk, -1).indices
    out["lm.out_norm"] = capture["out_norm"]
    out["lm.logits"] = capture["logits"]
    if plan.cfg_kind == "speaker":
        out["twin.prompt"] = plan.twin.input_ids.to(torch.int64)
        out["twin.logits"] = read_branch(lm, plan.twin, rows)


def read_stepwise(lm, branch, rows, step):
    """The branch's prompt read whole, then the generated rows but the last one at a time, as
    `generate_rows` reads them: `step(k)` gives the keyword arguments of the k-th (from 1)."""
    from zonos3.reference.lm import LMCache

    cache = LMCache()
    conditioning = {"speaker_rows": branch.speaker_rows(), "condition_rows": branch.condition_rows()}
    lm(branch.input_ids.to(torch.int64), cache, **conditioning)
    return [
        lm(row[None].to(torch.int64), cache, **conditioning, **step(k))
        for k, row in enumerate(rows[:-1], 1)
    ]


def laci_tensors(lm, plan, rows, language, checkpoint, out):
    """The probe's readouts of the generated rows read one at a time after the prompt, unmasked and
    with every probed head masked around the text's middle token."""
    from zonos3.reference.lm import ProbeSpec
    from zonos3.tts.laci import LaciHeads
    from zonos3.tts.probe import locate_text_span

    laci = checkpoint / "web/laci"
    heads = LaciHeads.load(laci / json.loads((laci / "index.json").read_text())[language])
    start, length = locate_text_span(plan.cond.input_ids, lm.config.n_codebooks)
    out["laci.text"] = torch.tensor([start, length])
    center = length // 2
    windows = {head: (center - radius + 1, center + radius - 1) for head, radius in heads.radius.items()}
    for name, masked in (("laci.readout", None), ("laci.masked.readout", windows)):
        probe = ProbeSpec(heads.heads, start, length, masked)
        outputs = read_stepwise(lm, plan.cond, rows, lambda _: {"probe": probe})
        out[name] = torch.tensor([output.probe[-1] for output in outputs], dtype=torch.float32)
        if masked is not None:
            out["laci.masked.logits"] = torch.stack([output.logits[-1] for output in outputs])


def steering_tensors(lm, plan, rows, out):
    """The generated rows read one at a time with the hidden controls' deltas of their frames."""
    from zonos3.reference.synth import steer_fn

    steer = steer_fn(plan, None)
    outputs = read_stepwise(lm, plan.cond, rows, lambda frame: {"hidden_deltas": steer(frame)})
    out["steering.logits"] = torch.stack([output.logits[-1] for output in outputs])


def take_frames(plan, rows, eos, lm):
    """The undelayed frames the reference's end-of-stream decode reads (`StreamDecoder`, whole
    mode): the silence prefill's and the generated ones before the end of audio."""
    from zonos3.tts.delay import undelay_window

    c = lm.config
    prefill = [] if plan.prefill_rows is None else list(plan.prefill_rows[:, : c.n_codebooks])
    buffer = [row.tolist() for row in prefill] + [row[: c.n_codebooks].tolist() for row in rows]
    end = len(buffer) - (c.n_codebooks - 1)
    if eos is not None:
        end = min(end, eos + len(prefill))
    return undelay_window(buffer, 0, end, c.n_codebooks, c.audio_pad_id)


def codec_tensors(checkpoint, decoder, codes, out):
    from zonos3.codec.hybrid10_dual_encoding.base_model import Patch
    from zonos3.tokenizer import matched_codec

    codec = "opus_dual_3n_600k_sched600k_r4096_step600000"
    model = matched_codec.load_model(codec, "cpu", decoder=decoder)
    packed = codes.T[None].to(torch.int64)
    with torch.inference_mode():
        x = model.latent(packed)
        out["codec.latent"] = x[0].T
        for index, stage in enumerate(model.stages):
            x = stage(x)
            if isinstance(stage, Patch):
                out[f"codec.stage.{index - 1}"] = x[0].T
        out[f"codec.stage.{len(model.stages) - 1}"] = x[0].T
        for branch, (magnitude, phase) in enumerate(spectra_logs(model.head, x)):
            out[f"codec.head.{branch}"] = torch.cat((magnitude, phase), -1)
        entry = matched_codec.entry(codec)
        out["codec.audio"] = matched_codec.decode_model(model, codes[None], entry)[0]
    out["codec.codes"] = codes.to(torch.int64)


def spectra_logs(head, x):
    """Each branch's log-magnitudes and phases, `[rows, bins]` each, before the clamp."""
    hidden = head.norm(head.blocks(x).transpose(1, 2))
    for linear in head.outs:
        log_magnitude, phase = linear(hidden)[0].float().chunk(2, dim=-1)
        yield log_magnitude, phase


def dump_case(name, case, checkpoint, lm, goldens):
    from zonos3.reference import synth

    assets = synth.ReferenceAssets.load(steer_bundle=checkpoint / STEERING)
    out = {"case": torch.frombuffer(bytearray(json.dumps(case).encode()), dtype=torch.uint8)}
    fields = {key: value for key, value in case.items() if key not in ("voice", "speaker")}
    request = {**fields, **speaker_request(case, checkpoint, assets, lm, out)}
    request["text_normalization"] = False
    plan = synth.plan_prompt(lm, request, assets=assets, device="cpu")
    attempt = synth.generate_rows(
        lm,
        plan.cond,
        sampling=synth.Sampling.from_request(plan.request),
        seed=plan.seed,
        max_tokens=plan.max_tokens,
        stop_id=lm.config.eoa_id,
        twin=plan.twin,
        cfg_scale=plan.cfg_scale,
        steer=synth.steer_fn(plan, None),
    )
    cond = plan.cond
    out["prompt"] = cond.input_ids.to(torch.int64)
    speaker_row = cond.speaker_row if cond.speaker_embedding is not None else -1
    out["speaker.row"] = torch.tensor([speaker_row])
    if cond.speaker_embedding is not None:
        out["speaker.embedding"] = cond.speaker_embedding.reshape(-1)
    out["condition.row"] = torch.tensor([cond.condition_token_start])
    if cond.condition_values is not None:
        out["condition.buckets"] = torch.tensor(cond.condition_values, dtype=torch.int64)
    out["rows"] = torch.stack(attempt.rows).to(torch.int64)
    out["eos"] = torch.tensor([-1 if attempt.eos_frame is None else attempt.eos_frame])
    lm_tensors(lm, plan, attempt.rows, out)
    laci_tensors(lm, plan, attempt.rows, case["language"], checkpoint, out)
    if case.get("controls"):
        steering_tensors(lm, plan, attempt.rows, out)
    codes = take_frames(plan, attempt.rows, attempt.eos_frame, lm)
    codec_tensors(checkpoint, plan.request.decoder or "keep2_plain", codes, out)
    tensors = {key: contiguous(value) for key, value in out.items()}
    save_file(tensors, str(goldens / f"golden_f32_{name}.safetensors"))
    rows = f"{len(cond.input_ids)} prompt rows, {len(attempt.rows)} rows"
    print(f"{name}: {rows}, {len(codes)} frames")


def dump_encode(checkpoint, goldens):
    """The clip encoder's tensors of `ENCODE_VOICE`'s clip, lane by lane."""
    from torch.nn import functional as F

    from zonos3.codec.hybrid10_dual_encoding.model import MossCodec
    from zonos3.codec.resample_exact import resample_exact
    from zonos3.codec.s1dac.losses import SemanticTeacher
    from zonos3.tokenizer.dual_reference import prepare_reference

    state = torch.load(checkpoint / GENERATOR, map_location="cpu", weights_only=True, mmap=True)
    model = MossCodec(state["config"]["model"])
    model.load_state_dict(state["generator"], strict=True, assign=True)
    model.eval()
    teacher = SemanticTeacher(str(checkpoint / TEACHER), layer=16, dtype=torch.float32)
    voice = checkpoint / VOICES / ENCODE_VOICE
    wav, rate = sf.read(f"{voice}.wav", dtype="float32", always_2d=True)
    clip = prepare_reference(torch.from_numpy(wav.T.copy()), rate, 60.0)
    frames = -(-clip.shape[-1] // HOP)
    internal = resample_exact(clip[None], model.to_internal)
    internal = F.pad(internal, (0, frames * INTERNAL_HOP - internal.shape[-1]))
    out = {"encode.clip": clip[0], "encode.shipped": torch.from_numpy(np.load(f"{voice}.codes.npy")).to(torch.int64)}
    codes, start, lane = [], 0, 0
    while start < frames:
        context = 0 if start == 0 else LANE_CONTEXT
        count = min(frames - start, LANE - context)
        left = start - context
        lane_codes = encode_lane(model, teacher, (internal, clip), (left, context + count), out, lane)
        codes.append(lane_codes[context : context + count])
        start, lane = start + count, lane + 1
    out["encode.codes"] = torch.cat(codes).to(torch.int64)
    tensors = {key: contiguous(value) for key, value in out.items()}
    save_file(tensors, str(goldens / "golden_f32_encode.safetensors"))
    print(f"encode: {frames} frames in {lane} lanes")


def encode_lane(model, teacher, signals, span, out, lane):
    """One lane: frames `span[0]` to `span[0] + span[1]` of the clip, zero-padded to `LANE`; its
    stages, teacher, pooled frames and codes into `out`; returns its codes `[LANE, 10]`."""
    from zonos3.codec.hybrid10_dual_encoding.inference import extract_ssl
    from zonos3.codec.hybrid10_dual_encoding.base_model import MossStage
    from zonos3.codec.s1dac.losses import average_ssl_frames
    from zonos3.codec.s1dac.same_data.npy_ogg_dataset import Wav2Vec2BertFeaturePreprocessor

    (internal, clip), (left, length) = signals, span
    acoustic = torch.zeros(1, 1, LANE * INTERNAL_HOP)
    acoustic[..., : length * INTERNAL_HOP] = internal[..., left * INTERNAL_HOP : (left + length) * INTERNAL_HOP]
    external = clip[:, left * HOP : (left + length) * HOP]
    semantic = torch.zeros(1, 1, LANE * HOP)
    semantic[..., : external.shape[-1]] = external
    x, stage = acoustic, 0
    for module in model.encoder:
        x = module(x)
        if isinstance(module, MossStage):
            out[f"encode.{lane}.stage.{stage}"] = x[0].T
            stage += 1
    info = {}
    Wav2Vec2BertFeaturePreprocessor(SAMPLE_RATE)(semantic[0], info)
    out[f"encode.{lane}.features"] = info["w2v_bert_input_features"]
    ssl = extract_ssl(semantic, teacher)
    out[f"encode.{lane}.teacher"] = ssl[0]
    window = model.cfg["dual_encoding"]["window_ratio"]
    out[f"encode.{lane}.pooled"] = average_ssl_frames(ssl, LANE, window)[0].T
    codes = model.quantize_dual(x, ssl)["codes"][0].T.to(torch.int64)
    out[f"encode.{lane}.codes"] = codes
    return codes


def contiguous(tensor):
    """A captured value (a tensor, or the reference's numpy capture) as a saveable tensor."""
    tensor = torch.as_tensor(tensor).detach()
    return (tensor.float() if tensor.is_floating_point() else tensor).contiguous()


def utf8(text):
    return torch.frombuffer(bytearray(text.encode()), dtype=torch.uint8)


def dump_replays(clone, goldens):
    """The LACI replay fixtures of the clone, but those with a duration target or span steering."""
    names, tensors = [], {}
    for trace in sorted((clone / REPLAYS).glob("*.trace.json")):
        name = trace.name.removesuffix(".trace.json")
        spec = json.loads(trace.read_text())
        if spec.get("mode") != "laci" or "duration_target" in spec or "follower" in spec:
            continue
        names.append(name)
        tensors[f"laci.{name}.trace"] = utf8(trace.read_text())
        tensors[f"laci.{name}.expected"] = utf8((trace.parent / f"{name}.expected.json").read_text())
    tensors["laci.replays"] = utf8(json.dumps(names))
    save_file(tensors, str(goldens / "golden_f32_laci_replay.safetensors"))
    print(f"laci replays: {', '.join(names)}")


def main():
    source, checkpoint, cases, goldens = (Path(argument) for argument in sys.argv[1:5])
    sys.path.insert(0, str(source))
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    read_locally(checkpoint)
    goldens.mkdir(parents=True, exist_ok=True)
    lm = load_lm(checkpoint)
    for name, case in json.loads(cases.read_text()).items():
        dump_case(name, case, checkpoint, lm, goldens)
    dump_replays(source.parents[1], goldens)
    with torch.inference_mode():
        dump_encode(checkpoint, goldens)


if __name__ == "__main__":
    main()
