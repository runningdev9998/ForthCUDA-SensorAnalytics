\ sensor_analytics.fs — Industrial sensor batch statistics demo.
\
\ Demonstrates calling GPU-accelerated mean/std computation from Forth
\ via GForth's C-library FFI. The use case is batch analysis of
\ high-frequency temperature sensor readings in a manufacturing
\ monitoring system.
\
\ Usage:  LD_LIBRARY_PATH=. gforth forth/sensor_analytics.fs
\
\ Note: The C library uses 4-byte IEEE 754 floats. All array access
\ in Forth uses sf@ / sf! / sfloats to match the C representation.

\ ============================================================
\ FFI binding to libcudafirth.so
\ ============================================================

c-library cudafirth
  s" cudafirth" add-lib

  \c #include <stddef.h>
  \c extern void compute_mean_and_std(const float* h_data, int n, float* out_mean, float* out_std);

  c-function cuda-mean-std compute_mean_and_std a n a a -- void

end-c-library

\ ============================================================
\ Constants
\ ============================================================

1024 1024 * 2 * constant #readings    \ 2 097 152 sensor readings (~2 M)
25e                constant base-temp  \ Baseline temperature in degrees C
10e               constant noise-range \ Peak-to-peak noise amplitude (C)

\ ============================================================
\ Float array utilities (C-compatible 4-byte floats)
\ ============================================================

: sfloat-array  ( n -- addr )  sfloats allocate throw ;

\ ============================================================
\ Simulated sensor data generation
\
\ Models a temperature sensor centered at 25 C with +/-5 C of
\ pseudorandom variation, representative of a thermocouple on
\ a process pipe with normal operating fluctuation.
\ ============================================================

variable seed
utime drop seed !

: prng  ( -- u )  seed @ 1103515245 * 12345 + dup seed ! ;

: float-noise  ( f: -- noise )
  prng $FFFF and s>f 65536e f/        \ f: [0, 1)
  0.5e f-                              \ f: [-0.5, +0.5)
  noise-range f* ;                     \ f: [-5, +5) C

: fill-sensor-data  ( addr n -- )
  0 do
    base-temp float-noise f+
    over i sfloats + sf!               \ write 4-byte C float
  loop drop ;

\ ============================================================
\ Output formatting
\ ============================================================

6 set-precision

: .header  ( -- )
  cr ." === ForthCUDA-SensorAnalytics ===" cr
  ." Industrial Sensor Batch Statistics Demo" cr cr
  ." Sensor readings : " #readings . cr
  ." Simulated range : ~25.0 C baseline with +/-5 C noise" cr ;

: .result  ( f: mean std -- )
  fswap
  ." Mean temperature : " f. ." C" cr
  ." Std deviation    : " f. ." C" cr ;

: .elapsed  ( c-addr u ms -- )
  rot rot type ."  elapsed      : " . ." ms" cr ;

\ ============================================================
\ GPU path — calls CUDA shared library via FFI
\
\ Allocates a small output buffer, passes pointers into it as
\ the out_mean and out_std arguments to the C function, then
\ reads results onto the Forth floating-point stack. All GPU
\ memory management is hidden inside the shared library.
\ ============================================================

: sensor-batch-stats  ( addr n -- ) ( f: -- mean std )
  2 sfloats allocate throw >r         \ output buffer: two C floats
  r@ r@ sfloat+                       \ push out_mean and out_std addrs
  cuda-mean-std                        \ GPU computes; writes 4-byte floats
  r@ sf@                              \ read mean onto FP stack
  r@ sfloat+ sf@                      \ read std onto FP stack
  r> free throw ;                     \ free output buffer

\ ============================================================
\ CPU reference — pure Forth, for timing comparison
\
\ Two-pass algorithm: first computes mean, then computes
\ standard deviation in a second pass using the stored mean.
\ Uses sf@ to read the same 4-byte float buffer the GPU path
\ would consume.
\ ============================================================

fvariable cpu-mean-tmp

: cpu-mean-std  ( addr n -- ) ( f: -- mean std )
  >r                                   \ save n on return stack

  \ Pass 1: mean = sum(x_i) / n
  0e
  dup r@ 0 do
    dup i sfloats + sf@ f+
  loop drop
  r@ s>f f/                            \ FP: mean
  fdup cpu-mean-tmp f!                 \ save for pass 2

  \ Pass 2: std = sqrt( sum((x_i - mean)^2) / n )
  0e
  dup r@ 0 do
    dup i sfloats + sf@
    cpu-mean-tmp f@ f- fdup f*         \ (x_i - mean)^2
    f+
  loop drop
  r> s>f f/                            \ FP: mean variance
  fsqrt                                \ FP: mean std
  drop ;                               \ consume addr

\ ============================================================
\ Timing utility
\ ============================================================

: usec>ms  ( ud -- ms )  1000 um/mod nip ;

\ ============================================================
\ Main demo
\ ============================================================

: run-demo  ( -- )
  .header

  \ Allocate and fill sensor data buffer
  #readings sfloat-array              ( addr )
  dup #readings fill-sensor-data

  \ --- GPU path ---
  cr ." --- GPU-accelerated (CUDA) ---" cr
  utime 2>r
  dup #readings sensor-batch-stats    ( addr ) ( f: mean std )
  utime 2r> d-                        ( ud: elapsed-us )
  usec>ms >r
  .result
  s" GPU" r> .elapsed

  \ --- CPU path ---
  cr ." --- CPU reference (pure Forth) ---" cr
  utime 2>r
  dup #readings cpu-mean-std          ( addr ) ( f: mean std )
  utime 2r> d-
  usec>ms >r
  .result
  s" CPU" r> .elapsed

  \ Cleanup
  free throw
  cr ." Done." cr
;

run-demo bye
