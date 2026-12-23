# Kernel optimization log

Cycles are per `mac4_i4` call. Variants marked "probe" were timed on a copy of the loop; all of them pass the register-product check.

## kept | qkv / inner loop | A loads between the MACs, addresses from pointers | 548 -> 502
Why: with a vtmm at the head of the 8-entry ROB, the loads queued behind it are the only work the LSU has. Loading stage s + 1's rows one before each MAC of stage s, with no addi beside them, keeps it busier. `m full`: qkv 266,002 -> 256,151, whole step 2,685,318 -> 2,592,470. The extra pointers add 810 register loads/stores to qkv (spills in the caller are a guess).

## failed | qkv / inner loop | pointers only, loads left after the MACs (probe) | 548 -> 551
Why: the loads still arrive in one group behind four vtmms. Guess.

## failed | qkv / inner loop | A loads before each MAC, addi kept (probe) | 548 -> 541
Why: each addi takes a ROB entry next to its load, so fewer loads fit. The version without them reaches 502.

## failed | qkv / inner loop | A load after each MAC (probe) | 548 -> 533, with pointers 520
Why: a load before each MAC does better with pointers (502). Guess: the first load then enters ahead of the first vtmm instead of behind it.
