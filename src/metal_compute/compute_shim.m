// The Metal side of the compute device:
// one device and queue, one compiled library and a cache of pipelines, work
// encoded into an open command buffer and committed only at a sync or at the
// encode limit, and a pool of shared buffers reused by size.
//
// Compiled with ARC. Everything the Nim side holds is a retained pointer
// (`__bridge_retained`); a buffer is given back through `mcb_release`, and a
// context lives until `mcb_close` gives it back (the Nim side calls it when the device
// that holds the context is collected).
//
// Every entry point that sends a message runs inside its own
// `@autoreleasepool`: the Nim threads that call in have no pool of their own,
// and a receiver ARC retains and autoreleases outside one is never released
// (each buffer whose `contents` was read stayed alive for the whole run).

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <string.h>

typedef struct {
  long libraryCompiles;
  long pipelinesCreated;
  long dispatches;
  long commits;
  long poolHits;
  long poolMisses;
  long pooledBytes;
  long sourceCompiles;   // kernel sources compiled by mcb_dispatch_source, per context
  long openContexts;     // contexts mcb_open made and mcb_close has not released, per process
} McbStats;

// The library is compiled once per process, and the pipelines
// come from one cache: both belong to the system device, which every context
// opens.
static id<MTLLibrary> sharedLibrary = nil;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *sharedPipelines = nil;
static long sharedLibraryCompiles = 0;
static long sharedPipelinesCreated = 0;
static long sharedOpenContexts = 0;   // guarded by @synchronized([McbContext class])

@interface McbContext : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLCommandBuffer> open;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@property(nonatomic, strong) NSMutableArray<id<MTLCommandBuffer>> *committed;
@property(nonatomic, strong) NSMutableDictionary<NSNumber *, NSMutableArray<id<MTLBuffer>> *> *pool;
// The buffers mcb_alloc gave out and mcb_release has not taken back, by address: the
// Nim side holds each of them retained, and mcb_close releases the ones still out.
@property(nonatomic, strong) NSMutableSet<NSNumber *> *outstanding;
@property(nonatomic) long encoded;
@property(nonatomic) long encodeLimit;
@property(nonatomic) long poolLimit;
@property(nonatomic) McbStats stats;
// The pipelines of the kernel sources launched through mcb_dispatch_source: by source, oldest first in `sourceOrder`. Per context, not per process: a
// source that arrives from outside must not stay for as long as the process.
@property(nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *sourcePipelines;
@property(nonatomic, strong) NSMutableArray<NSString *> *sourceOrder;
@end

@implementation McbContext
@end

static void writeError(char *out, int outLen, NSString *msg) {
  if (out == NULL || outLen <= 0) return;
  const char *s = msg.UTF8String;
  if (s == NULL) s = "(no message)";
  strncpy(out, s, (size_t)outLen - 1);
  out[outLen - 1] = '\0';
}

// Buffers are pooled by their length rounded up to a page, so that sizes
// that differ by a few bytes share a bucket.
static NSUInteger roundedLength(long bytes) {
  const NSUInteger page = 16384;
  NSUInteger b = bytes < 1 ? 1 : (NSUInteger)bytes;
  return (b + page - 1) / page * page;
}

void *mcb_open(const char *source, long encodeLimit, long poolLimit, char *err, int errLen) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      writeError(err, errLen, @"no Metal device");
      return NULL;
    }
    @synchronized([McbContext class]) {
      if (sharedLibrary == nil) {
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                      options:options
                                                        error:&error];
        if (library == nil) {
          writeError(err, errLen, [NSString stringWithFormat:@"compiling the kernels: %@",
                                   error.localizedDescription]);
          return NULL;
        }
        sharedLibrary = library;
        sharedPipelines = [NSMutableDictionary new];
        sharedLibraryCompiles += 1;
      }
    }
    McbContext *ctx = [McbContext new];
    ctx.device = device;
    ctx.queue = [device newCommandQueue];
    if (ctx.queue == nil) {
      writeError(err, errLen, @"cannot create a command queue");
      return NULL;
    }
    ctx.committed = [NSMutableArray new];
    ctx.pool = [NSMutableDictionary new];
    ctx.outstanding = [NSMutableSet new];
    ctx.encodeLimit = encodeLimit < 1 ? 1 : encodeLimit;
    ctx.poolLimit = poolLimit < 0 ? 0 : poolLimit;
    @synchronized([McbContext class]) { sharedOpenContexts += 1; }
    return (__bridge_retained void *)ctx;
  }
}

void mcb_set_encode_limit(void *handle, long limit) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    ctx.encodeLimit = limit < 1 ? 1 : limit;
  }
}

static void commitOpen(McbContext *ctx) {
  if (ctx.open == nil) return;
  [ctx.encoder endEncoding];
  [ctx.open commit];
  [ctx.committed addObject:ctx.open];
  ctx.encoder = nil;
  ctx.open = nil;
  ctx.encoded = 0;
  McbStats s = ctx.stats;
  s.commits += 1;
  ctx.stats = s;
}

static id<MTLComputePipelineState> pipelineFor(McbContext *ctx, const char *name, char *err, int errLen) {
  NSString *key = [NSString stringWithUTF8String:name];
  @synchronized([McbContext class]) {
    id<MTLComputePipelineState> state = sharedPipelines[key];
    if (state != nil) return state;
    id<MTLFunction> fn = [sharedLibrary newFunctionWithName:key];
    if (fn == nil) {
      writeError(err, errLen, [NSString stringWithFormat:@"no kernel %@", key]);
      return nil;
    }
    NSError *error = nil;
    state = [ctx.device newComputePipelineStateWithFunction:fn error:&error];
    if (state == nil) {
      writeError(err, errLen, [NSString stringWithFormat:@"pipeline %@: %@", key,
                               error.localizedDescription]);
      return nil;
    }
    sharedPipelines[key] = state;
    sharedPipelinesCreated += 1;
    return state;
  }
}

// The command buffer and encoder the next dispatch goes into: the open ones, or new ones.
static int ensureOpen(McbContext *ctx, char *err, int errLen) {
  if (ctx.open != nil) return 1;
  ctx.open = [ctx.queue commandBuffer];
  ctx.encoder = [ctx.open computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
  if (ctx.open == nil || ctx.encoder == nil) {
    writeError(err, errLen, @"cannot open a command buffer");
    ctx.open = nil;
    ctx.encoder = nil;
    return 0;
  }
  return 1;
}

// Encodes one kernel with `nbufs` buffers bound at indices 0.. and `nargs`
// small arguments bound after them by value: over `grid` threads when
// `groups` is 0, otherwise over `grid` threadgroups of `group` threads each.
static int encodeKernel(McbContext *ctx, const char *kernel, void *const *bufs, int nbufs,
                        const void *const *args, const int *argLens, int nargs,
                        MTLSize grid, NSUInteger group, int groups, char *err, int errLen) {
  id<MTLComputePipelineState> state = pipelineFor(ctx, kernel, err, errLen);
  if (state == nil) return 0;
  if (!ensureOpen(ctx, err, errLen)) return 0;
  id<MTLComputeCommandEncoder> enc = ctx.encoder;
  [enc setComputePipelineState:state];
  for (int i = 0; i < nbufs; i++) {
    [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:0 atIndex:(NSUInteger)i];
  }
  for (int j = 0; j < nargs; j++) {
    [enc setBytes:args[j] length:(NSUInteger)argLens[j] atIndex:(NSUInteger)(nbufs + j)];
  }
  if (groups) {
    if (group > state.maxTotalThreadsPerThreadgroup) {
      writeError(err, errLen, [NSString stringWithFormat:@"%s takes at most %lu threads per group, asked %lu",
                               kernel, (unsigned long)state.maxTotalThreadsPerThreadgroup,
                               (unsigned long)group]);
      return 0;
    }
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
  } else {
    NSUInteger width = state.maxTotalThreadsPerThreadgroup;
    if (width > 256) width = 256;
    if (width > grid.width) width = grid.width;
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  }
  McbStats s = ctx.stats;
  s.dispatches += 1;
  ctx.stats = s;
  ctx.encoded += 1;
  if (ctx.encoded >= ctx.encodeLimit) commitOpen(ctx);
  return 1;
}

// One thread per element of a 1-D grid of `threads`.
int mcb_dispatch(void *handle, const char *kernel, void *const *bufs, int nbufs,
                 const void *const *args, const int *argLens, int nargs, long threads,
                 char *err, int errLen) {
  @autoreleasepool {
    return encodeKernel((__bridge McbContext *)handle, kernel, bufs, nbufs, args, argLens, nargs,
                        MTLSizeMake((NSUInteger)threads, 1, 1), 0, 0, err, errLen);
  }
}

// The pipeline of a kernel source: compiled on the first launch, then held (at most `limit`
// of them, the oldest dropped first). The flags are those of the library of the fixed kernels.
static id<MTLComputePipelineState> sourcePipelineFor(McbContext *ctx, const char *source,
                                                     const char *entry, long limit,
                                                     char *err, int errLen) {
  NSString *key = [NSString stringWithFormat:@"%s\n%s", entry, source];
  id<MTLComputePipelineState> held = ctx.sourcePipelines[key];
  if (held != nil) return held;
  MTLCompileOptions *options = [MTLCompileOptions new];
  options.mathMode = MTLMathModeSafe;
  NSError *error = nil;
  id<MTLLibrary> library = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                    options:options
                                                      error:&error];
  if (library == nil) {
    writeError(err, errLen, [NSString stringWithFormat:@"compiling the kernel source: %@",
                             error.localizedDescription]);
    return nil;
  }
  NSString *name = [NSString stringWithUTF8String:entry];
  id<MTLFunction> fn = [library newFunctionWithName:name];
  if (fn == nil) {
    writeError(err, errLen, [NSString stringWithFormat:@"no kernel %@ in the source", name]);
    return nil;
  }
  id<MTLComputePipelineState> state = [ctx.device newComputePipelineStateWithFunction:fn error:&error];
  if (state == nil) {
    writeError(err, errLen, [NSString stringWithFormat:@"pipeline %@: %@", name,
                             error.localizedDescription]);
    return nil;
  }
  if (ctx.sourcePipelines == nil) {
    ctx.sourcePipelines = [NSMutableDictionary new];
    ctx.sourceOrder = [NSMutableArray new];
  }
  while (limit > 0 && (long)ctx.sourceOrder.count >= limit) {
    [ctx.sourcePipelines removeObjectForKey:ctx.sourceOrder.firstObject];
    [ctx.sourceOrder removeObjectAtIndex:0];
  }
  ctx.sourcePipelines[key] = state;
  [ctx.sourceOrder addObject:key];
  McbStats s = ctx.stats;
  s.sourceCompiles += 1;
  ctx.stats = s;
  return state;
}

// One thread per element of a 1-D grid of `threads`, with the kernel of a source: the buffers
// are bound at `bufSlots[i]` from byte `bufOffsets[i]`, the small arguments by value at
// `argSlots[j]`. Metal binds 31 buffer-argument slots.
int mcb_dispatch_source(void *handle, const char *source, const char *entry, long cacheLimit,
                        void *const *bufs, const long *bufOffsets, const int *bufSlots, int nbufs,
                        const void *const *args, const int *argLens, const int *argSlots, int nargs,
                        long threads, char *err, int errLen) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    for (int i = 0; i < nbufs; i++) {
      if (bufSlots[i] < 0 || bufSlots[i] >= 31 || bufOffsets[i] < 0) {
        writeError(err, errLen, [NSString stringWithFormat:@"buffer slot %d offset %ld", bufSlots[i], bufOffsets[i]]);
        return 0;
      }
    }
    for (int j = 0; j < nargs; j++) {
      if (argSlots[j] < 0 || argSlots[j] >= 31 || argLens[j] < 1 || argLens[j] > 4096) {
        writeError(err, errLen, [NSString stringWithFormat:@"argument slot %d of %d bytes", argSlots[j], argLens[j]]);
        return 0;
      }
    }
    id<MTLComputePipelineState> state = sourcePipelineFor(ctx, source, entry, cacheLimit, err, errLen);
    if (state == nil) return 0;
    if (!ensureOpen(ctx, err, errLen)) return 0;
    id<MTLComputeCommandEncoder> enc = ctx.encoder;
    [enc setComputePipelineState:state];
    for (int i = 0; i < nbufs; i++) {
      [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:(NSUInteger)bufOffsets[i]
             atIndex:(NSUInteger)bufSlots[i]];
    }
    for (int j = 0; j < nargs; j++) {
      [enc setBytes:args[j] length:(NSUInteger)argLens[j] atIndex:(NSUInteger)argSlots[j]];
    }
    NSUInteger width = state.maxTotalThreadsPerThreadgroup;
    if (width > 256) width = 256;
    if (width > (NSUInteger)threads) width = (NSUInteger)threads;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    McbStats s = ctx.stats;
    s.dispatches += 1;
    ctx.stats = s;
    ctx.encoded += 1;
    if (ctx.encoded >= ctx.encodeLimit) commitOpen(ctx);
    return 1;
  }
}

// A grid of (gx, gy, gz) threadgroups of `group` threads.
int mcb_dispatch_groups(void *handle, const char *kernel, void *const *bufs, int nbufs,
                        const void *const *args, const int *argLens, int nargs,
                        long gx, long gy, long gz, long group, char *err, int errLen) {
  @autoreleasepool {
    return encodeKernel((__bridge McbContext *)handle, kernel, bufs, nbufs, args, argLens, nargs,
                        MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz),
                        (NSUInteger)group, 1, err, errLen);
  }
}

// Commits what is open and waits for every committed command buffer; the
// first one that failed is reported.
int mcb_sync(void *handle, char *err, int errLen) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    commitOpen(ctx);
    NSString *failure = nil;
    for (id<MTLCommandBuffer> cb in ctx.committed) {
      [cb waitUntilCompleted];
      if (failure == nil && cb.status == MTLCommandBufferStatusError) {
        failure = [NSString stringWithFormat:@"command buffer failed: %@",
                   cb.error.localizedDescription];
      }
    }
    [ctx.committed removeAllObjects];
    if (failure != nil) {
      writeError(err, errLen, failure);
      return 0;
    }
    return 1;
  }
}

// Gives a context back, once: waits for what was committed (as mcb_sync does), drops the
// pool and the pipelines of the sources, and releases the context that mcb_open retained.
// Nothing that mentions `handle` may run after this: the buffers still out are released
// here, and none is given back through mcb_release afterwards.
// A command buffer that failed is logged here, since the caller of a close has nowhere
// to put an error.
void mcb_close(void *handle) {
  if (handle == NULL) return;
  @autoreleasepool {
    McbContext *ctx = (__bridge_transfer McbContext *)handle;
    commitOpen(ctx);
    for (id<MTLCommandBuffer> cb in ctx.committed) {
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError) {
        NSLog(@"nim-metal-compute: a command buffer failed before its device closed: %@",
              cb.error.localizedDescription);
      }
    }
    [ctx.committed removeAllObjects];
    [ctx.pool removeAllObjects];
    // The device that held the context is gone, so nothing can hand these back any more:
    // the record of dropped NaN, which the device's own reference cycle keeps from freeing.
    for (NSNumber *address in ctx.outstanding) {
      id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)(void *)(uintptr_t)address.unsignedLongValue;
      (void)buf;
    }
    [ctx.outstanding removeAllObjects];
    ctx.sourcePipelines = nil;
    ctx.sourceOrder = nil;
    @synchronized([McbContext class]) { sharedOpenContexts -= 1; }
  }
}

static int encodeZero(McbContext *ctx, id<MTLBuffer> buf, char *err, int errLen) {
  void *bufs[1] = {(__bridge void *)buf};
  return mcb_dispatch((__bridge void *)ctx, "k_zero", bufs, 1, NULL, NULL, 0,
                      (long)(buf.length / 4), err, errLen);
}

// Zero-filled shared memory of at least `bytes`. A buffer from the pool may
// still be read by queued work, so it is zeroed by a kernel in queue order
// and `*queued` is set; a new buffer is zeroed here.
void *mcb_alloc(void *handle, long bytes, int *queued, char *err, int errLen) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    NSUInteger length = roundedLength(bytes);
    *queued = 0;
    NSMutableArray<id<MTLBuffer>> *bucket = ctx.pool[@(length)];
    McbStats s = ctx.stats;
    if (bucket.count > 0) {
      id<MTLBuffer> buf = bucket.lastObject;
      [bucket removeLastObject];
      s.poolHits += 1;
      s.pooledBytes -= (long)length;
      ctx.stats = s;
      if (!encodeZero(ctx, buf, err, errLen)) return NULL;
      *queued = 1;
      void *out = (__bridge_retained void *)buf;
      [ctx.outstanding addObject:@((uintptr_t)out)];
      return out;
    }
    id<MTLBuffer> buf = [ctx.device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (buf == nil) {
      writeError(err, errLen, [NSString stringWithFormat:@"cannot allocate %lu bytes",
                               (unsigned long)length]);
      return NULL;
    }
    memset(buf.contents, 0, length);
    s.poolMisses += 1;
    ctx.stats = s;
    void *out = (__bridge_retained void *)buf;
    [ctx.outstanding addObject:@((uintptr_t)out)];
    return out;
  }
}

// Gives a buffer back: into the pool while it holds less than the limit,
// otherwise to Metal. Queued work that still uses it keeps it alive.
void mcb_release(void *handle, void *buffer) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    [ctx.outstanding removeObject:@((uintptr_t)buffer)];
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buffer;
    McbStats s = ctx.stats;
    if (s.pooledBytes + (long)buf.length <= ctx.poolLimit) {
      NSNumber *key = @(buf.length);
      NSMutableArray<id<MTLBuffer>> *bucket = ctx.pool[key];
      if (bucket == nil) {
        bucket = [NSMutableArray new];
        ctx.pool[key] = bucket;
      }
      [bucket addObject:buf];
      s.pooledBytes += (long)buf.length;
      ctx.stats = s;
    }
  }
}

// Gives every pooled buffer back to Metal (nim-compute's `trim`). Buffers in
// use are not in the pool; queued work that still uses a pooled one keeps it
// alive until it completes.
void mcb_trim(void *handle) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    [ctx.pool removeAllObjects];
    McbStats s = ctx.stats;
    s.pooledBytes = 0;
    ctx.stats = s;
  }
}

void *mcb_contents(void *buffer) {
  @autoreleasepool {
    return [(__bridge id<MTLBuffer>)buffer contents];
  }
}

void mcb_stats(void *handle, McbStats *out) {
  @autoreleasepool {
    McbContext *ctx = (__bridge McbContext *)handle;
    *out = ctx.stats;
    @synchronized([McbContext class]) {
      out->libraryCompiles = sharedLibraryCompiles;
      out->pipelinesCreated = sharedPipelinesCreated;
      out->openContexts = sharedOpenContexts;
    }
  }
}
