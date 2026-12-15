#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *device;
    void *queue;
    void *library;
} FusorMetalContext;

typedef struct {
    uint64_t recommended_working_set;
    uint64_t max_buffer_length;
    uint32_t has_unified_memory;
    char name[128];
} FusorMetalDeviceInfo;

typedef struct {
    double gpu_seconds;
    int32_t status;
} FusorMetalTiming;

int32_t fusor_metal_init(
    const char *metal_source,
    size_t source_len,
    FusorMetalContext *out_ctx,
    FusorMetalDeviceInfo *out_info,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            snprintf(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            return -1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            snprintf(err_buf, err_cap, "newCommandQueue returned nil");
            return -2;
        }
        NSString *source = [[NSString alloc] initWithBytes:metal_source
                                                    length:source_len
                                                  encoding:NSUTF8StringEncoding];
        if (!source) {
            snprintf(err_buf, err_cap, "invalid UTF-8 Metal source");
            return -3;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        // MTLLanguageVersion3_1 = (3 << 16) + 1; avoids @available compiler-rt symbol under Rust -nodefaultlibs.
        opts.languageVersion = (MTLLanguageVersion)((3 << 16) + 1);
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            // MTLMathModeSafe = 0
            [opts setValue:@0 forKey:@"mathMode"];
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:opts error:&error];
        if (!library) {
            const char *msg = error ? [[error localizedDescription] UTF8String] : "unknown error";
            snprintf(err_buf, err_cap, "newLibraryWithSource failed: %s", msg);
            return -4;
        }
        out_ctx->device = (__bridge_retained void *)device;
        out_ctx->queue = (__bridge_retained void *)queue;
        out_ctx->library = (__bridge_retained void *)library;

        out_info->recommended_working_set = [device recommendedMaxWorkingSetSize];
        out_info->max_buffer_length = [device maxBufferLength];
        out_info->has_unified_memory = [device hasUnifiedMemory] ? 1u : 0u;
        const char *dev_name = [[device name] UTF8String];
        snprintf(out_info->name, sizeof(out_info->name), "%s", dev_name ? dev_name : "Apple GPU");
        return 0;
    }
}

void fusor_metal_destroy(FusorMetalContext *ctx) {
    @autoreleasepool {
        if (ctx->library) {
            CFRelease(ctx->library);
            ctx->library = NULL;
        }
        if (ctx->queue) {
            CFRelease(ctx->queue);
            ctx->queue = NULL;
        }
        if (ctx->device) {
            CFRelease(ctx->device);
            ctx->device = NULL;
        }
    }
}

void *fusor_metal_pipeline(
    const FusorMetalContext *ctx,
    const char *fn_name,
    uint32_t *out_max_threads,
    uint32_t *out_simd_width,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx->device;
        id<MTLLibrary> library = (__bridge id<MTLLibrary>)ctx->library;
        NSString *name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) {
            snprintf(err_buf, err_cap, "Metal function not found: %s", fn_name);
            return NULL;
        }
        NSError *error = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) {
            const char *msg = error ? [[error localizedDescription] UTF8String] : "unknown error";
            snprintf(err_buf, err_cap, "pipeline %s failed: %s", fn_name, msg);
            return NULL;
        }
        *out_max_threads = (uint32_t)[pso maxTotalThreadsPerThreadgroup];
        *out_simd_width = (uint32_t)[pso threadExecutionWidth];
        return (__bridge_retained void *)pso;
    }
}

void fusor_metal_release(void *handle) {
    @autoreleasepool {
        if (handle) {
            CFRelease(handle);
        }
    }
}

void *fusor_metal_buffer_alloc(const FusorMetalContext *ctx, size_t len, void **out_ptr) {
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)ctx->device;
        size_t alloc_len = len > 0 ? len : 16;
        id<MTLBuffer> buf = [device newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!buf) {
            *out_ptr = NULL;
            return NULL;
        }
        *out_ptr = [buf contents];
        return (__bridge_retained void *)buf;
    }
}

typedef struct {
    void *cmd_buf;
    void *encoder;
} FusorMetalBatch;

int32_t fusor_metal_batch_begin(const FusorMetalContext *ctx, FusorMetalBatch *out_batch) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
        if (!cmd) {
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            return -2;
        }
        out_batch->cmd_buf = (__bridge_retained void *)cmd;
        out_batch->encoder = (__bridge_retained void *)enc;
        return 0;
    }
}

void fusor_metal_batch_set_pipeline(const FusorMetalBatch *batch, void *pso_handle) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_handle;
    [enc setComputePipelineState:pso];
}

void fusor_metal_batch_set_buffer(
    const FusorMetalBatch *batch,
    void *buf_handle,
    size_t offset,
    uint32_t index
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
    [enc setBuffer:buf offset:offset atIndex:index];
}

void fusor_metal_batch_set_bytes(
    const FusorMetalBatch *batch,
    const void *data,
    size_t len,
    uint32_t index
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    [enc setBytes:data length:len atIndex:index];
}

void fusor_metal_batch_memory_barrier(const FusorMetalBatch *batch) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void fusor_metal_batch_dispatch(
    const FusorMetalBatch *batch,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void fusor_metal_batch_dispatch_indirect(
    const FusorMetalBatch *batch,
    void *indirect_buf_handle,
    size_t indirect_offset,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z
) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch->encoder;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)indirect_buf_handle;
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    [enc dispatchThreadgroupsWithIndirectBuffer:buf
                           indirectBufferOffset:indirect_offset
                          threadsPerThreadgroup:tg];
}

FusorMetalTiming fusor_metal_batch_commit_wait(FusorMetalBatch *batch) {
    @autoreleasepool {
        FusorMetalTiming result;
        result.gpu_seconds = 0.0;
        result.status = 0;
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)batch->encoder;
        id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)batch->cmd_buf;
        batch->encoder = NULL;
        batch->cmd_buf = NULL;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            result.status = (int32_t)[cmd status];
            return result;
        }
        double start = [cmd GPUStartTime];
        double end = [cmd GPUEndTime];
        if (end >= start && start > 0.0) {
            result.gpu_seconds = end - start;
        }
        return result;
    }
}
