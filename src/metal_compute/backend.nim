## The Metal device behind nim-compute's interface.
## Only nim-compute's `select` imports this module, under `-d:computeMetal`;
## code above compute names the device "metal" and never sees Metal.
##
## The kernels are `kernels.metal`, compiled once per process; `compute_shim.m`
## keeps the queue, the pipelines, the open command buffer and the buffer pool.
## An operation here only encodes: the host waits at `sync`, which nim-compute
## calls before it reads or writes a buffer.
##
## The operations other than `gemm` are nim-compute's `gpu_ops`, instantiated
## with `MetalKernels` (how a kernel is encoded, where scratch memory comes
## from); the CUDA device instantiates the same ones. The math operations take
## float32 (Metal has no float64).
##
## Why not MPS for gemm: the views `ops` hands in may be
## transposed, strided, batched with a stride of 0, or bfloat16, which
## MPSMatrix would need copied into its own layout first. The kernel reads
## them as they are into threadgroup memory and multiplies with simdgroup
## matrices.

import std/math
import compute/[q4k_gpu, conv1d_gpu]
import compute/[device, delta_rule, gpu_ops, kernel_launch]

{.compile("compute_shim.m", "-fobjc-arc").}
{.passL: "-framework Metal -framework Foundation".}

const
  kernelSource = withElementwiseKernels(staticRead("kernels.metal"), elementwiseKernelsMetal) & "\n" & q4kGpuSource & conv1dGpuSource
  defaultEncodeLimit* = 512        ## dispatches per command buffer before it is committed
  defaultPoolLimit* = 1 shl 30     ## bytes the reuse pool may hold
  errLen = 512

type
  MetalContextObj = object of RootObj
    ## What `Device.state` holds for a Metal device: the native context `mcbOpen` made, which
    ## `=destroy` gives back once, when the device (and with it this state) is collected.
    handle: pointer

  MetalContext = ref MetalContextObj

  McbStats {.bycopy.} = object
    libraryCompiles, pipelinesCreated, dispatches, commits: clong
    poolHits, poolMisses, pooledBytes: clong
    sourceCompiles: clong
    openContexts: clong

  PipelineStats* = object
    ## What the device has done since it opened (METALC-02 to 04). The
    ## library and the pipelines are counted for the process.
    libraryCompiles*, pipelinesCreated*: int
    dispatches*, commits*: int
    poolHits*, poolMisses*: int
    pooledBytes*: int
    sourceCompiles*: int
      ## Kernel sources this device compiled for `launchKernel` (COMPUTE-K-04): a source it
      ## still holds is not compiled again. Counted for the device, not the process.
    openContexts*: int
      ## Native contexts opened and not yet released, counted for the process (METALC-07).

proc mcbOpen(source: cstring, encodeLimit, poolLimit: clong, err: cstring, errLen: cint): pointer {.importc: "mcb_open", cdecl.}
proc mcbClose(ctx: pointer) {.importc: "mcb_close", cdecl.}
proc mcbSetEncodeLimit(ctx: pointer, limit: clong) {.importc: "mcb_set_encode_limit", cdecl.}
proc mcbDispatch(ctx: pointer, kernel: cstring, bufs: ptr pointer, nbufs: cint,
                 args: ptr pointer, argLens: ptr cint, nargs: cint, threads: clong,
                 err: cstring, errLen: cint): cint {.importc: "mcb_dispatch", cdecl.}
proc mcbDispatchGroups(ctx: pointer, kernel: cstring, bufs: ptr pointer, nbufs: cint,
                       args: ptr pointer, argLens: ptr cint, nargs: cint, gx, gy, gz, group: clong,
                       err: cstring, errLen: cint): cint {.importc: "mcb_dispatch_groups", cdecl.}
proc mcbDispatchSource(ctx: pointer, source, entry: cstring, cacheLimit: clong,
                       bufs: ptr pointer, bufOffsets: ptr clong, bufSlots: ptr cint, nbufs: cint,
                       args: ptr pointer, argLens: ptr cint, argSlots: ptr cint, nargs: cint,
                       threads: clong, err: cstring, errLen: cint): cint {.importc: "mcb_dispatch_source", cdecl.}
proc mcbSync(ctx: pointer, err: cstring, errLen: cint): cint {.importc: "mcb_sync", cdecl.}
proc mcbAlloc(ctx: pointer, bytes: clong, queued: ptr cint, err: cstring, errLen: cint): pointer {.importc: "mcb_alloc", cdecl.}
proc mcbRelease(ctx: pointer, buffer: pointer) {.importc: "mcb_release", cdecl.}
proc mcbTrim(ctx: pointer) {.importc: "mcb_trim", cdecl.}
proc mcbContents(buffer: pointer): pointer {.importc: "mcb_contents", cdecl.}
proc mcbStats(ctx: pointer, stats: ptr McbStats) {.importc: "mcb_stats", cdecl.}

proc `=destroy`(c: MetalContextObj) {.raises: [].} =
  if c.handle != nil: mcbClose(c.handle)

proc message(buf: array[errLen, char]): string =
  for c in buf:
    if c == '\0': break
    result.add c

proc contextOf(dev: Device): Result[pointer, ComputeError] {.raises: [].} =
  ## The native context of a device that `newMetalDevice` opened; `cekDevice` for any other.
  if dev.isNil or dev.state.isNil or not (dev.state of MetalContext):
    return err(computeErr(cekDevice, "metal: not a device that newMetalDevice opened"))
  ok(MetalContext(dev.state).handle)

proc mustContextOf(dev: Device): pointer {.raises: [].} =
  ## For an entry that cannot return an error: a device of another backend reaching it is a
  ## bug of the caller.
  let c = contextOf(dev)
  doAssert c.isOk, "metal: " & (if c.isErr: c.error.msg else: "")
  c.get

# --- memory ---------------------------------------------------------------

proc metalAlloc(dev: Device, bytes: int): Result[pointer, ComputeError] {.nimcall, raises: [], gcsafe.} =
  var err: array[errLen, char]
  var queued: cint = 0
  let ctx = ? contextOf(dev)
  let handle = mcbAlloc(ctx, clong(bytes), addr queued, cast[cstring](addr err[0]), errLen)
  if handle.isNil:
    return err(computeErr(cekOutOfMemory, "metal: " & message(err)))
  if queued != 0: markPending(dev)
  ok(handle)

proc metalFree(dev: Device, handle: pointer, bytes: int) {.nimcall, raises: [], gcsafe.} =
  mcbRelease(mustContextOf(dev), handle)

proc metalHostPointer(dev: Device, handle: pointer): pointer {.nimcall, raises: [], gcsafe.} =
  mcbContents(handle)

proc metalCopyIn(dev: Device, handle: pointer, offset: int, src: pointer,
                 bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  if bytes > 0:
    copyMem(cast[pointer](cast[uint](mcbContents(handle)) + uint(offset)), src, bytes)
  ok()

proc metalCopyOut(dev: Device, handle: pointer, offset: int, dst: pointer,
                  bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  if bytes > 0:
    copyMem(dst, cast[pointer](cast[uint](mcbContents(handle)) + uint(offset)), bytes)
  ok()

proc metalSync(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  var err: array[errLen, char]
  let ctx = ? contextOf(dev)
  if mcbSync(ctx, cast[cstring](addr err[0]), errLen) == 0:
    return err(computeErr(cekBackend, "metal: " & message(err)))
  ok()

proc metalTrim(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## Empties the reuse pool (METALC-06); the next allocations are new buffers.
  mcbTrim(? contextOf(dev))
  ok()

# --- dispatching kernels ---------------------------------------------------

type MetalKernels = object
  ## nim-compute's `gpu_ops` instantiated for Metal.

proc dispatch(_: typedesc[MetalKernels], dev: Device, kernel: string, buffers: openArray[Buffer],
              args: openArray[(pointer, int)], grid: array[3, int], group: int): Result[void, ComputeError] =
  ## Encodes `kernel` over `grid[0]` threads (`group` 0) or `grid` threadgroups of `group` threads.
  for g in grid:
    if g > int(high(int32)):
      return err(computeErr(cekShape, "metal: a grid of " & $grid & " in one dispatch"))
  var bufs = newSeq[pointer](buffers.len)
  for i, b in buffers: bufs[i] = b.handle
  var ptrs = newSeq[pointer](args.len)
  var lens = newSeq[cint](args.len)
  for i, a in args:
    ptrs[i] = a[0]
    lens[i] = cint(a[1])
  # One-dimensional: the thread count bound after the arguments, as the CUDA device passes it.
  # The generated kernels (nim-kernel-gen's `kg_count`) read it; the hand-written ones, which
  # are dispatched with exactly `grid[0]` threads, leave the index unbound in their signature.
  var count = uint32(grid[0])
  if group == 0:
    if grid[0] > int(high(uint32)):
      return err(computeErr(cekShape, "metal: " & $grid[0] & " threads in one dispatch"))
    ptrs.add addr count
    lens.add cint(sizeof(uint32))
  let ctx = ? contextOf(dev)
  var err: array[errLen, char]
  let bufp = if bufs.len > 0: addr bufs[0] else: nil
  let argp = if ptrs.len > 0: addr ptrs[0] else: nil
  let lenp = if lens.len > 0: addr lens[0] else: nil
  let done =
    if group == 0:
      mcbDispatch(ctx, kernel.cstring, bufp, cint(bufs.len), argp, lenp, cint(ptrs.len),
                  clong(grid[0]), cast[cstring](addr err[0]), errLen)
    else:
      mcbDispatchGroups(ctx, kernel.cstring, bufp, cint(bufs.len), argp, lenp, cint(ptrs.len),
                        clong(grid[0]), clong(grid[1]), clong(grid[2]), clong(group),
                        cast[cstring](addr err[0]), errLen)
  if done == 0:
    return err(computeErr(cekBackend, "metal " & kernel & ": " & message(err)))
  markPending(dev)
  ok()

proc scratch(_: typedesc[MetalKernels], dev: Device, floats: int): Result[Buffer, ComputeError] =
  ## Shared memory from the pool. A buffer dropped while its work is queued goes back to the
  ## pool, which hands it out again only to work queued after it.
  let bytes = floats * sizeof(float32)
  let handle = ? metalAlloc(dev, bytes)
  noteAllocated()
  ok(Buffer(device: dev, handle: handle, byteLen: bytes, host: mcbContents(handle)))

# --- matrix product -------------------------------------------------------

proc metalGemm(dev: Device, a, b, c: View, transA, transB, accumulate: bool
              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let p = ? gemmParams(a, b, c, transA, transB, accumulate)
  if c.numel == 0: return ok()
  let r = c.dims.len
  let batches = if r == 3: c.dims[0] else: 1
  # Tiles of 64 x 64 (`kernels.metal`'s GEMM_BM, GEMM_BN), 128 threads each.
  MetalKernels.dispatch(dev, gemmKernel(p), [a.buffer, b.buffer, c.buffer], [arg(p)],
         [(c.dims[r - 1] + 63) div 64, (c.dims[r - 2] + 63) div 64, batches], 128)

# --- a kernel from its source ----------------------------------------------

proc metalKernel(dev: Device, src: KernelSource, args: openArray[KernelArg], threads: uint32
                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## COMPUTE-K-03, K-04. The arguments go to the slots of `src.params`; the command buffer is
  ## the one every other operation encodes into, so a launch is ordered with them.
  var bound = bindKernelArgs(src, args, threads)
  var bufs: seq[pointer]
  var offsets: seq[clong]
  var bufSlots: seq[cint]
  var ptrs: seq[pointer]
  var lens, argSlots: seq[cint]
  for i in 0 ..< bound.len:
    if bound[i].isBuffer:
      bufs.add bound[i].buffer.handle
      offsets.add clong(bound[i].offset)
      bufSlots.add cint(bound[i].slot)
    else:
      ptrs.add addr bound[i].bytes[0]
      lens.add cint(bound[i].size)
      argSlots.add cint(bound[i].slot)
  let ctx = ? contextOf(dev)
  var err = newString(errLen)   # a string, not a char array: `cstring(err)` needs no cast
  let done = mcbDispatchSource(ctx, src.metal.cstring, src.entry.cstring, clong(kernelCacheLimit),
    (if bufs.len > 0: addr bufs[0] else: nil), (if offsets.len > 0: addr offsets[0] else: nil),
    (if bufSlots.len > 0: addr bufSlots[0] else: nil), cint(bufs.len),
    (if ptrs.len > 0: addr ptrs[0] else: nil), (if lens.len > 0: addr lens[0] else: nil),
    (if argSlots.len > 0: addr argSlots[0] else: nil), cint(ptrs.len),
    clong(threads), cstring(err), errLen)
  if done == 0:
    return err(computeErr(cekBackend, "metal " & src.entry & ": " & $cstring(err)))
  markPending(dev)
  ok()

# --- the device -----------------------------------------------------------

proc newMetalDevice*(encodeLimit = defaultEncodeLimit, poolLimit = defaultPoolLimit
                    ): Result[Device, ComputeError] {.raises: [].} =
  ## The system's Metal device, or `cekDevice` when there is none or the
  ## kernels do not compile. nim-compute's `select` opens one per thread.
  var err: array[errLen, char]
  let ctx = mcbOpen(kernelSource.cstring, clong(encodeLimit), clong(poolLimit),
                    cast[cstring](addr err[0]), errLen)
  if ctx.isNil:
    return err(computeErr(cekDevice, "metal: " & message(err)))
  let dev = Device(
    caps: Capabilities(name: "metal", dtypes: {dtFloat32}, hostVisible: true),
    state: MetalContext(handle: ctx),
    backend: Backend(
      alloc: metalAlloc, free: metalFree, hostPointer: metalHostPointer,
      copyIn: metalCopyIn, copyOut: metalCopyOut, sync: metalSync, trim: metalTrim,
      copyView: gpuCopyView[MetalKernels], fill: gpuFill[MetalKernels], gemm: metalGemm,
      gemvQ4K: gpuGemvQ4K[MetalKernels], snakeBeta: gpuSnake[MetalKernels], conv1d: gpuConv1d[MetalKernels],
      unary: gpuUnary[MetalKernels], unaryBackward: gpuUnaryBackward[MetalKernels],
      binary: gpuBinary[MetalKernels], reduce: gpuReduce[MetalKernels], softmax: gpuSoftmax[MetalKernels],
      rmsNorm: gpuRmsNorm[MetalKernels], rmsNormBackward: gpuRmsNormBackward[MetalKernels],
      rope: gpuRope[MetalKernels], causalMask: gpuCausalMask[MetalKernels],
      crossEntropyChunk: gpuCrossEntropyChunk[MetalKernels],
      crossEntropyChunkBackward: gpuCrossEntropyChunkBackward[MetalKernels],
      gatedDeltaRule: gpuGatedDeltaRule[MetalKernels], gatedDeltaRuleBackward: gpuGatedDeltaRuleBackward[MetalKernels],
      causalConv1d: gpuCausalConv1d[MetalKernels], causalConv1dBackward: gpuCausalConv1dBackward[MetalKernels],
      gatherRows: gpuGatherRows[MetalKernels], scatterAddRows: gpuScatterAddRows[MetalKernels],
      l2Normalize: gpuL2Normalize[MetalKernels], l2NormalizeBackward: gpuL2NormalizeBackward[MetalKernels],
      ssmScan: gpuSsmScan[MetalKernels], ssmScanBackward: gpuSsmScanBackward[MetalKernels],
      emaScan: gpuEmaScan[MetalKernels], emaScanBackward: gpuEmaScanBackward[MetalKernels],
      adamW: gpuAdamW[MetalKernels], kernel: metalKernel))
  # The record of dropped NaN the kernels write into.
  ? openNanFlags(dev)
  ok(dev)

proc pipelineStats*(dev: Device): PipelineStats {.raises: [].} =
  ## The counts of a device that `newMetalDevice` opened.
  var s: McbStats
  mcbStats(mustContextOf(dev), addr s)
  PipelineStats(libraryCompiles: int(s.libraryCompiles), pipelinesCreated: int(s.pipelinesCreated),
                dispatches: int(s.dispatches), commits: int(s.commits),
                poolHits: int(s.poolHits), poolMisses: int(s.poolMisses),
                pooledBytes: int(s.pooledBytes), sourceCompiles: int(s.sourceCompiles),
                openContexts: int(s.openContexts))

proc setEncodeLimit*(dev: Device, limit: int) {.raises: [].} =
  ## Dispatches per command buffer before it is committed (at least 1).
  mcbSetEncodeLimit(mustContextOf(dev), clong(limit))
