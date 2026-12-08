#![expect(
    unsafe_code,
    reason = "C-ABI wasm exports instantiated directly by Node V8 in benchmarks/run.mjs"
)]

use std::cell::RefCell;

use team::Team;

use crate::{CASES, PreparedCase};

thread_local! {
    static ACTIVE: RefCell<Option<(usize, PreparedCase)>> = const { RefCell::new(None) };
    static TEAM: Team = Team::global();
}

#[unsafe(no_mangle)]
pub extern "C" fn case_count() -> u32 {
    CASES.len() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn prepare_case(index: u32) -> i32 {
    let Some(spec) = CASES.get(index as usize) else {
        return 0;
    };
    let Some(prepared) = PreparedCase::prepare(spec.id) else {
        return 0;
    };
    ACTIVE.with(|slot| {
        *slot.borrow_mut() = Some((index as usize, prepared));
    });
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn run_case(index: u32, iters: u32) -> f32 {
    TEAM.with(|team| {
        ACTIVE.with(|slot| {
            let mut guard = slot.borrow_mut();
            let Some((loaded, case)) = guard.as_mut() else {
                return f32::NAN;
            };
            if *loaded != index as usize {
                return f32::NAN;
            }
            case.run(team, iters)
        })
    })
}
