# CS3006 Assignment 4: A Simple CUDA Renderer

**Name:** Syed Shahzaib Hussain  **Roll number:** 23L-0677  **Class:** BCS-7A (Section A)  **Instructor:** Dr. Abdul Qadeer

## 1. Machine Declaration

| Field | Value |
|---|---|
| Platform | Google Colab, free tier, default runtime (Ubuntu 24.04) |
| GPU model | Tesla T4 |
| Compute capability | 7.5 |
| SMs, GPU memory | 40 SMs, 14913 MB (from the programs' "Found 1 CUDA devices" banner); nvidia-smi: 15360 MiB |
| Driver version; "CUDA Version" | 580.82.07; CUDA Version 13.0 |
| nvcc version | Cuda compilation tools, release 13.0, V13.0.88 |
| OS and glibc | Ubuntu 24.04.4 LTS, glibc 2.39 |
| Host CPU, vCPUs, RAM | Intel Xeon CPU @ 2.00GHz, 2 vCPUs, 13,286,932 kB (12.7 GiB) |
| Build flags | Makefile defaults (`-O3 -m64`); Makefiles unmodified. Link workaround: `make` ran with `/usr/lib/x86_64-linux-gnu` first in `LD_LIBRARY_PATH` (see Section 4, "The bug that cost me the most"). Programs ran with Colab's normal library path. |
| Environment check | Both references ran (envcheck.txt): "Scan outputs are correct!" and "Correctness check passed" |

## 2. Part 1: SAXPY

N = 100 M floats, so the bytes counted are 3 × 4 B × 10⁸ = 1.2 × 10⁹ B. The table shows the three runs from `saxpy_output.txt`.

| Run | Overall (ms) | Overall (printed "GB/s") | Kernel only (ms) | Kernel only (printed "GB/s") |
|---|---|---|---|---|
| 1 | 283.284 | 3.945 | 4.813 | 232.195 |
| 2 | 289.941 | 3.855 | 4.684 | 238.595 |
| 3 | 288.712 | 3.871 | 4.685 | 238.523 |

The overall timer covers both host-to-device copies, the kernel, and the device-to-host copy. The kernel-only
timer sits between two `cudaDeviceSynchronize()` calls. The sync after the launch is needed because kernel
launches are asynchronous. The sync before it is needed because a pageable host-to-device `cudaMemcpy` can return
before its DMA has finished. Run 1's kernel is slower (4.81 ms against 4.68 ms) because the first launch pays
one-time costs for loading the module, so I use runs 2–3. The program prints bytes/2³⁰ per second as "GB/s";
multiplying by 2³⁰/10⁹ = 1.0737 converts that to decimal GB/s. Kernel only: 238.6 × 1.0737 = **256.2 GB/s**.
Overall: 3.86 × 1.0737 = **4.15 GB/s**.

**Question 1.** My Assignment 2 SAXPY (CS149 A1 Program 5) ran in an Ubuntu 24.04 VM on an Intel Core i5-10310U
with 16 GB RAM. The numbers above come from a different machine: Colab's 2-vCPU Xeon host with a T4. My A2 report
did not record the SAXPY GB/s figures and I did not rerun it for this assignment, so I cannot quote a measured CPU number.
Instead I compare against the CPU's memory ceiling: dual-channel DDR4-2666 gives at most 2 × 8 B × 2666 MT/s =
**42.7 GB/s** (theoretical, not measured). That is an upper bound for any CPU SAXPY, since
Program 5 is bandwidth-bound too. I compare bandwidth, not time, because Program 5 uses N = 20 M and counts
4·N·4 bytes, while this program uses N = 100 M and counts 3·N·4 bytes. The GPU kernel alone reaches 256 GB/s, at
least 6× above that ceiling. End to end, though, the GPU version achieves only 4.15 GB/s, about 10× below the
CPU's ceiling, so the CPU version would very likely win. SAXPY performs 2 flops per 12 bytes, so every
version of it is limited by memory bandwidth, not arithmetic. The T4's DRAM is much faster than the CPU's, but
before the GPU can use it the data must cross PCIe, which is slower than the CPU's own memory bus. For a single
SAXPY, moving the data to the GPU costs far more than the computation it saves. The GPU only wins when data stays
on the device across many operations.

**Question 2.** The two timers differ by 289 / 4.68 ≈ **62×**, because each is limited by a different link.

- *Kernel only: GPU DRAM.* The T4's memory interface is 256 bits wide at 10 Gb/s per pin: 256 × 10 / 8 =
  **320 GB/s**, the figure I use. NVIDIA's datasheet lists 300 GB/s. Moving 1.2 GB takes at least 1.2e9 / 320e9 =
  3.75 ms. I measured 4.68 ms = 256 GB/s, **80 % of peak** (85 % of 300 GB/s). That is roughly what a streaming
  kernel achieves: DRAM never sustains its pin rate because of refresh, row switches and read/write turnaround.
- *Overall: PCIe.* The T4 sits on PCIe Gen3 ×16: 8 GT/s × 128/130 × 16 lanes / 8 = **15.75 GB/s per direction**.
  The datasheet's 32 GB/s adds both directions, but the copies here run one direction at a time. 0.8 GB goes in
  and 0.4 GB comes out, so the minimum is 1.2e9 / 15.75e9 ≈ 76 ms. I measured 289 ms = 4.15 GB/s, only **26 % of
  the link's peak**. The main reason is that `main.cpp` allocates the host arrays with `new[]`, so they are
  ordinary **pageable** memory. The GPU cannot DMA from pageable pages directly. For every copy, the driver first
  copies the data on the CPU into a pinned staging buffer, then DMAs that buffer, in chunks. Each byte crosses
  host memory twice, on a 2-vCPU virtual machine. Pinned host memory (`cudaMallocHost`) would remove the staging
  copy. This is the same effect as the 5.3 GB/s the Stanford handout reports for its AWS machine.

## 3. Part 2: scan and find_repeats

**exclusive_scan** is a work-efficient (Blelloch) scan, done in place on `result`, with one kernel launch per
tree level and 256 threads per block. For `rounded = nextPow2(N) = 2^k` it launches k−1 up-sweep kernels, then one
`cudaMemset` that sets the root to 0, then k down-sweep kernels. That is 39 kernel launches for N = 1 M (2²⁰) and
51 for N = 40 M (2²⁶). Each launch has one thread per iteration of the inner parallel loop: at level `twod`,
thread *k* owns the pair that starts at *i* = *k*·2·`twod`. So a level has `ceil(N / 2·twod)` useful threads, and
that number halves at every level: it falls to 2 at the last up-sweep level and is 1 at the first down-sweep level.

I launch threads only for pairs that start below N. A pair starting at *i* ≥ N touches only padding slots ≥ N.
A real slot *j* < N gets its final value only from pairs that contain *j*, and those start at ≤ *j*. Skipping the
padding pairs is therefore exact, it is safe even though the padding is uninitialised, and it saves about 40 % of
the work at 10, 20 and 40 M, which lie just above powers of two.

**find_repeats** uses three data-parallel steps and no atomics:

1. `flag_repeats_kernel` writes `flags[i] = (i+1 < length && A[i] == A[i+1])`. The `i+1 < length` test stops it
   reading past the real data, because the buffer is allocated at power-of-two size.
2. An in-place `exclusive_scan` turns each flag into that index's output slot: the number of repeats before it.
3. `scatter_repeats_kernel` writes `out[scan[i]] = i` wherever `scan[i+1] ≠ scan[i]`; that difference is exactly
   the flag. The slots are distinct and increasing, so the output is compact and in order.

The scatter writes into the input buffer, which is no longer needed, so the timed region contains no
`cudaMalloc`. The count is `scan[length−1]`, because the last element cannot start a pair.

```
Scan Score Table:
| Element Count   | Ref Time        | Student Time    | Score           |
| 1000000         | 0.529           | 0.294           | 1.25            |
| 10000000        | 8.769           | 4.59            | 1.25            |
| 20000000        | 17.542          | 9.223           | 1.25            |
| 40000000        | 34.527          | 18.439          | 1.25            |
|                                   | Total score:    | 5.0/5.0         |

Find_repeats Score Table:
| Element Count   | Ref Time        | Student Time    | Score           |
| 1000000         | 1.069           | 0.334           | 1.25            |
| 10000000        | 13.059          | 5.121           | 1.25            |
| 20000000        | 21.102          | 10.25           | 1.25            |
| 40000000        | 42.409          | 20.531          | 1.25            |
|                                   | Total score:    | 5.0/5.0         |
```

## 4. Part 3: renderer

**Score table** (Colab T4, 1024×1024 pixels, from `checker_render.txt`):

```
| Scene Name      | Ref Time (T_ref) | Your Time (T)   | Score           |
| rgb             | 0.2687           | 0.2749          | 9               |
| rand10k         | 3.0754           | 1.9231          | 9               |
| rand100k        | 39.1601          | 23.9096         | 9               |
| pattern         | 0.507            | 0.3373          | 9               |
| snowsingle      | 32.7293          | 8.5602          | 9               |
| biglittle       | 17.3703          | 13.6456         | 9               |
| rand1M          | 230.2451         | 76.0107         | 9               |
| micro2M         | 438.3803         | 129.7713        | 9               |
|                                    | Total score:    | 72/72           |
```

**Decomposition.** One thread block owns one 32×32 tile of pixels, and each of its 1024 threads owns one pixel.
The block walks the circle array in batches of 1024 circles. Each batch has three steps:

1. *Cull (parallel across circles).* Thread *t* tests circle `batch + t` against the tile's bounding box, first
   with `circleInBoxConservative` and then with the exact `circleInBox`.
2. *Compact.* A shared-memory exclusive scan (`sharedMemExclusiveScan`) over the 0/1 results gives every surviving
   circle a slot in a shared list. An exclusive scan preserves order, so the list is sorted by circle index.
3. *Shade (parallel across pixels).* Every thread blends the listed circles into its own pixel, in list order.

**Order and atomicity.** Each pixel is read, blended and written by exactly one thread, and its colour lives in a
register: one global read at the start of the kernel, one global write at the end. Nothing else can touch the
pixel in between, so there is no race, and there is no atomic operation or lock anywhere in the renderer. Order
holds at every level: batches are processed in increasing order, the scan keeps circle order within a batch, and
the shading loop walks the list from slot 0 upward. For example, circles 7 and 8 are both in batch 0, and the
scan gives 7 the smaller slot, so 7 is always blended before 8.

**Synchronisation.** Per batch:

- A `__syncwarp()` before the scan. The provided warp scan uses `__activemask()`, and the
  `if (circleIndex < numCircles)` just before it could leave a warp split.
- The scan's own internal barriers.
- Three `__syncthreads()`:
  - **(A)** after the scan, so every thread's slot, and the batch count read from the last thread's slot, are
    visible to all threads;
  - **(B)** after the list is written, so no warp starts shading from a half-written list;
  - **(C)** after shading, so the next batch cannot overwrite the list while a slower warp is still reading it.

Threads that fall outside the image still take part in culling and reach every barrier; they just own no pixel.
The tile box is clamped to the image edge, so the renderer is correct for any image size. The sweep tested
256, 512, 768 and 1024.

**Reducing communication.**

- Each pixel goes to global memory twice in total, instead of one read-modify-write per covering circle.
- Circle position and radius are staged in shared memory (`sCircle`), so the shading loop reads them as
  broadcasts instead of global loads.
- Culling means a pixel only evaluates circles that touch its tile.
- No temporary global buffers are allocated. Nothing is allocated in the timed region, and `rand1M`/`micro2M`
  cannot exhaust device memory.

Shared memory is 36 KB per block: sInTile 4 KB, sSlot 4 KB, scan scratch 8 KB, sCircleIndex 4 KB, sCircle 16 KB.

**How I arrived at this design.** The starter renderer gives each thread one circle, so threads race on shared
pixels and break both order and atomicity. My first correct version, tagged `correct-baseline`, gave each thread
one pixel and looped over *all* circles in order. It is correct by construction and passed `-c` on rgb, rand10k,
pattern, biglittle and snowsingle at 256 and 768 pixels. It is slow, because every pixel tests every circle, so I did
not time it with the checker. I then added tile culling with 16×16 tiles. That version scored 71/72. Everything was
within 1.2× of the reference except snowsingle, at 1.30× (8 of 9 points), and rand1M and micro2M were only just
inside the limit. Culling costs (number of tiles × number of circles), and at 1024² there are 4096 tiles of 16×16
but only 1024 of 32×32. So I tried 32×32 tiles: 4× fewer circle tests, 4× fewer reads of circle data, and 4× fewer
barrier rounds per circle. I expected the 1024-thread blocks to hurt, because a T4 SM holds at most 1024 threads,
so only one block fits and no second block can hide the barrier waits. The measurement showed the opposite:

| Scene (ms) | Reference | 16×16 tiles | 32×32 tiles |
|---|---|---|---|
| snowsingle | 26.98 | 35.13 (8 pts) | 9.75 |
| rand100k | 37.29 | 38.50 | 21.22 |
| rand1M | 227.35 | 230.43 | 75.75 |
| micro2M | 433.29 | 440.38 | 129.13 |
| Total score | | 71/72 | 72/72 |

(Both tile columns come from the same session; each was compared against the reference timed in its own run.)
I kept 32×32 (commit "Experiment: 32x32 tiles…") and abandoned 16×16. The 4× cut in culling work far outweighs
the loss of a second resident block.

**Interpreting the table.** Tiling pays off most in the circle-heavy scenes: rand1M, micro2M and snowsingle run 3–4×
faster than the reference, because their time is dominated by culling, which the large tiles make 4× cheaper. The
hardest scenes to beat were the smallest: rgb (0.275 ms against 0.269, 1.02×) and pattern. Their frame time is
mostly the image-clear kernel and launch overhead, which better culling cannot reduce. Among the large scenes,
biglittle gained the least (13.6 ms against 17.4, 1.27× faster). A few very large circles cover almost every tile,
so every pixel has to blend many circles: the scene is limited by shading work, not culling, and the tiles have
very uneven amounts of work.

**The bug that cost me the most.** My first renderer build on Colab failed at the final link step with
`libGL.so: undefined reference to '_glapi_tls_Current'`. SAXPY and scan had built fine, and the CUDA file itself
compiled, so the problem was in the system libraries. I first assumed the OpenGL packages were broken or
mismatched after installing `freeglut3-dev`, but reinstalling them changed nothing. Running `ldd` on the system
`libGL.so` showed what was really happening. Its two dependencies, `libGLdispatch.so.0` and `libGLX.so.0`, were
resolving to NVIDIA's copies in `/usr/lib64-nvidia/`, because Colab puts that directory first in
`LD_LIBRARY_PATH`, and the linker uses that path to find a library's dependencies. `nm -D` then confirmed that
NVIDIA's `libGLdispatch.so.0` does not export `_glapi_tls_Current`, while the system copy does. The fix puts
`/usr/lib/x86_64-linux-gnu` first in `LD_LIBRARY_PATH` while running `make` only, through a small wrapper around
`make`. It changes no Makefile and no build flag. At run time the reference binaries and my program both load
NVIDIA's own matching set of libraries, which is why the environment check had passed. I have declared this in
Section 1.

## 5. Correctness beyond the checker

- **Correctness sweep** (`correctness_sweep.txt`): final line *"Cases where the reference passes and yours fails:
  0"*. Every case passed for my programs:
  - scan and find_repeats at 1, 2, 3, 255, 256, 257, 1000, 65536 and 1000003 elements, on both "ones" and random input;
  - all 14 scenes at 256, 512, 768 and 1024 pixels with seeds 0, 1 and 2.
- **`sanitizer_scan.txt`:** memcheck reports "ERROR SUMMARY: 0 errors" for both scan and find_repeats (n = 1000003).
- **`sanitizer_render.txt`:**
  - memcheck reports 0 errors for rand10k and biglittle at 256 pixels;
  - racecheck reports "0 hazards displayed (0 errors, 0 warnings)" for rand10k at 256 pixels.
- **Limits of this evidence.** memcheck does not look for races. racecheck only examines shared memory, and both
  tools see only the code paths these runs executed. My renderer's global memory is free of races because of the
  ownership argument in Section 4: each pixel has exactly one reader and writer. The sanitizer logs support that
  argument but do not replace it.

## 6. AI disclosure

I used Claude (Anthropic, through Claude Code) extensively for this assignment:
- to explain the assignment and the addendum;
- to write the SAXPY, scan/find_repeats and renderer code (both the baseline and the tiled version);
- to rewrite `envcheck.sh` and `sweep.sh`, whose text in the PDF was garbled;
- to build the Colab notebook that ran every step;
- to diagnose the libGL link error and a `set -o pipefail` problem in my notebook;
- to draft this write-up.

I ran every build, checker, sweep and sanitizer run myself on the Colab T4 declared above, and every number here
comes from those runs. The choice between 16×16 and 32×32 tiles was made by measurement on that GPU.
