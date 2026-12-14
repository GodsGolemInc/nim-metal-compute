## E tests of the Metal device (METALC-01 to 04). The
## conformance tests of nim-compute (`nim testMetal` there) are METALC-01's
## main part; this file adds what they do not reach (the RMSNorm gradients on
## Metal) and the batching, pipeline and pool counts. Runs on a Mac with Metal.

import std/[unittest, sequtils]
import compute
import metal_compute/backend

proc lcg(state: var uint64): float32 =
  state = state * 6364136223846793005'u64 + 1442695040888963407'u64
  float32(float64(state shr 11) / float64(1'u64 shl 53) * 2.0 - 1.0)

proc upload(dev: Device, dims: openArray[int], seed: uint64): View =
  result = newView(dev, dtFloat32, dims).get
  var s = seed
  var bytes = newSeq[byte](elementCount(dims) * 4)
  for i in 0 ..< elementCount(dims):
    let f = lcg(s)
    copyMem(addr bytes[i * 4], unsafeAddr f, 4)
  writeBytes(result.buffer, 0, bytes).get

proc floats(v: View): seq[float64] =
  let bytes = readBytes(v.buffer, v.offset, v.numel * 4).get
  for i in 0 ..< v.numel:
    var f: float32
    copyMem(addr f, unsafeAddr bytes[i * 4], 4)
    result.add float64(f)

proc bits(v: View): seq[byte] = readBytes(v.buffer, v.offset, v.numel * 4).get

suite "METALC-01: what the conformance tests do not reach":
  # SPEC: METALC-01
  test "Given rows with a weight When rmsNormBackward runs on Metal Then dx and dw agree with the CPU":
    let (rows, n, eps) = (5, 37, 1e-6)
    let cpu = selectDevice("cpu").get
    let metal = selectDevice("metal").get
    var outs: seq[seq[seq[float64]]]
    for dev in [cpu, metal]:
      let x = upload(dev, [rows, n], 1)
      let w = upload(dev, [n], 2)
      let g = upload(dev, [rows, n], 3)
      let dx = newView(dev, dtFloat32, [rows, n]).get
      let dw = newView(dev, dtFloat32, [n]).get
      check rmsNormBackward(x, g, eps, some(w), some(dx), some(dw)).isOk
      let dxOnly = newView(dev, dtFloat32, [rows, n]).get
      check rmsNormBackward(x, g, eps, dx = some(dxOnly)).isOk
      outs.add @[floats(dx), floats(dw), floats(dxOnly)]
    for i in 0 ..< 3:
      for j in 0 ..< outs[0][i].len:
        let (want, got) = (outs[0][i][j], outs[1][i][j])
        check abs(got - want) <= 1e-5 + 1e-5 * abs(want)

  # SPEC: METALC-01
  test "Given products larger than one tile, transposed, batched, in bfloat16 and accumulating When gemm runs on Metal Then it agrees with the CPU":
    let cpu = selectDevice("cpu").get
    let metal = selectDevice("metal").get
    for (m, n, k, transA, transB, accumulate, bf16, batch) in [
        (130, 200, 70, false, false, false, false, 1), (129, 65, 300, true, false, true, false, 1),
        (64, 128, 64, false, true, false, true, 1), (70, 190, 33, true, true, true, true, 3)]:
      var outs: seq[seq[float64]]
      for dev in [cpu, metal]:
        let aDims = if transA: @[k, m] else: @[m, k]
        let bDims = if transB: @[n, k] else: @[k, n]
        let a = upload(dev, (if batch > 1: @[batch] & aDims else: aDims), 11)
        let b32 = upload(dev, bDims, 12)
        var b = b32
        if bf16:
          b = newView(dev, dtBFloat16, bDims).get
          check copy(b32, b).isOk
        if batch > 1:   # the weight repeated over the batch by a stride of 0
          b = viewOf(b.buffer, b.dtype, @[batch] & bDims, @[0] & contiguousStrides(bDims)).get
        let c = upload(dev, (if batch > 1: @[batch, m, n] else: @[m, n]), 13)
        check gemm(a, b, c, transA, transB, accumulate).isOk
        outs.add floats(c)
      var worst, scale = 0.0
      for i in 0 ..< outs[0].len:
        worst = max(worst, abs(outs[1][i] - outs[0][i]))
        scale = max(scale, abs(outs[0][i]))
      checkpoint $(m, n, k, transA, transB, accumulate, bf16, batch) & ": worst " & $worst & " of " & $scale
      check worst <= 1e-4 * scale

suite "METALC-02: the library and each pipeline are made once":
  # SPEC: METALC-02
  test "Given one kernel called 1,000 times When it runs Then one library compile and one pipeline for it":
    let dev = selectDevice("metal").get
    let x = upload(dev, [64], 4)
    let y = newView(dev, dtFloat32, [64]).get
    check unary(uoTanh, x, y).isOk
    check sync(dev).isOk
    let first = pipelineStats(dev)
    for _ in 0 ..< 999:
      check unary(uoTanh, x, y).isOk
    check sync(dev).isOk
    let after = pipelineStats(dev)
    check after.libraryCompiles == 1
    check after.pipelinesCreated == first.pipelinesCreated
    check after.dispatches - first.dispatches == 999

suite "METALC-03: work is sent in batches":
  proc chain(dev: Device, syncEach: bool): seq[byte] =
    ## 100 operations, each reading the last one's output.
    var a = upload(dev, [16, 16], 5)
    let b = upload(dev, [16, 16], 6)
    for i in 0 ..< 100:
      let c = newView(dev, dtFloat32, [16, 16]).get
      case i mod 4
      of 0: check gemm(a, b, c).isOk
      of 1: check unary(uoTanh, a, c).isOk
      of 2: check binary(boAdd, a, b, c).isOk
      else: check softmax(a, 1, c).isOk
      if syncEach: check sync(dev).isOk
      a = c
    bits(a)

  # SPEC: METALC-03
  test "Given 100 operations with no sync between them When read once at the end Then commits are at most dispatches over the limit, and the bits equal a sync after each":
    let limit = 16
    let batched = newMetalDevice(encodeLimit = limit).get
    check sync(batched).isOk
    let before = pipelineStats(batched)
    let once = chain(batched, syncEach = false)
    let after = pipelineStats(batched)
    let dispatches = after.dispatches - before.dispatches
    check dispatches >= 100
    # The read at the end commits what is still open: one more at most.
    check after.commits - before.commits <= (dispatches + limit - 1) div limit
    let stepwise = newMetalDevice(encodeLimit = limit).get
    check once == chain(stepwise, syncEach = true)

suite "METALC-04: buffers come back through the pool":
  # SPEC: METALC-04
  test "Given buffers allocated and dropped in a loop When it ends Then the pool served some, and the live count is where it began":
    let dev = newMetalDevice().get
    let live = liveBuffers()
    let before = pipelineStats(dev)
    for i in 0 ..< 50:
      let x = upload(dev, [128, 8], uint64(i + 10))
      block:
        let y = newView(dev, dtFloat32, [128, 8]).get
        check unary(uoExp, x, y).isOk
      # `y` went back to the pool with its exp still queued; what the pool
      # hands out next reads zero all the same.
      let z = newView(dev, dtFloat32, [128, 8]).get
      check floats(z).allIt(it == 0.0)
    check sync(dev).isOk
    let after = pipelineStats(dev)
    check after.poolHits - before.poolHits > 0
    check liveBuffers() == live

# The process's physical footprint, which counts the device's shared memory (macOS, libproc).
type RusageInfoV2 {.importc: "struct rusage_info_v2", header: "<libproc.h>".} = object
  ri_phys_footprint: uint64
proc procPidRusage(pid: cint, flavor: cint, buffer: ptr RusageInfoV2): cint
  {.importc: "proc_pid_rusage", header: "<libproc.h>".}
proc getpid(): cint {.importc, header: "<unistd.h>".}

proc footprint(): int =
  var info: RusageInfoV2
  doAssert procPidRusage(getpid(), 2, addr info) == 0   # RUSAGE_INFO_V2
  int(info.ri_phys_footprint)

suite "METALC-05: dropped buffers give their memory back":
  # SPEC: METALC-05
  test "Given a device without a pool When 8 MiB buffers are allocated, read from the host and dropped 200 times Then the footprint grows by less than 64 MiB":
    let dev = newMetalDevice(poolLimit = 0).get
    let before = footprint()
    for i in 0 ..< 200:
      let v = newView(dev, dtFloat32, [2048, 1024]).get
      check readBytes(v.buffer, 0, 4).get.len == 4
    let grown = footprint() - before
    checkpoint "grew " & $(grown shr 20) & " MiB"
    check grown < 64 shl 20

suite "METALC-06: trim empties the pool":
  # SPEC: METALC-06
  test "Given 16 buffers of 8 MiB dropped into the pool When the device is trimmed Then the pool holds nothing and the footprint falls by at least 64 MiB":
    let dev = newMetalDevice().get
    block:
      var views: seq[View]
      for i in 0 ..< 16:
        let v = newView(dev, dtFloat32, [2048, 1024]).get
        check readBytes(v.buffer, 0, 4).get.len == 4
        views.add v
    check pipelineStats(dev).pooledBytes >= 16 * (8 shl 20)
    let before = footprint()
    check trim(dev).isOk
    check pipelineStats(dev).pooledBytes == 0
    let fallen = before - footprint()
    checkpoint "fell " & $(fallen shr 20) & " MiB"
    check fallen >= 64 shl 20

proc useOnce(dev: Device) =
  let v = newView(dev, dtFloat32, [64, 64]).get
  check writeBytes(v.buffer, 0, newSeq[byte](64 * 64 * 4)).isOk
  check dev.sync().isOk

suite "METALC-07: a device's native context goes with the device":
  # SPEC: METALC-07
  test "Given a device opened, used and dropped 100 times When the cycle collector has run Then the open contexts are back to what they were":
    let probe = newMetalDevice().get
    GC_fullCollect()
    let before = pipelineStats(probe).openContexts
    for i in 0 ..< 100:
      let dev = newMetalDevice().get
      useOnce(dev)
    GC_fullCollect()
    let after = pipelineStats(probe).openContexts
    checkpoint "open contexts " & $before & " -> " & $after
    check after == before

  test "Given a buffer that outlives its device handle When the device handle is dropped first Then the buffer is freed without a crash and the context is released":
    let probe = newMetalDevice().get
    GC_fullCollect()
    let before = pipelineStats(probe).openContexts
    var views: seq[View]
    for i in 0 ..< 20:
      let dev = newMetalDevice().get
      let v = newView(dev, dtFloat32, [64, 64]).get
      check writeBytes(v.buffer, 0, newSeq[byte](64 * 64 * 4)).isOk
      views.add v
    GC_fullCollect()
    check pipelineStats(probe).openContexts == before + 20   # the buffers keep their devices
    views.setLen 0
    GC_fullCollect()
    check pipelineStats(probe).openContexts == before
