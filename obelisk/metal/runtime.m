// The host side of Metal graphs: compiles source, holds buffers and launches dispatches.
//
// `obelisk/metal/device.py` builds this file and calls it. All functions return NULL or a non-zero
// number on failure and then write why to `error`, which has room for ERROR_BYTES. Objects are
// returned as retained pointers.

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#define EXPORT __attribute__((visibility("default")))

enum { ERROR_BYTES = 8192 };

// The threads of a SIMD group that emitted source relies on.
enum { LANES = 32 };

typedef struct {
    void *pipeline;
    uint32_t first_arg;
    uint32_t num_args;
    uint32_t threadgroups;
    uint32_t threads;
    uint32_t threadgroup_bytes;
    uint32_t waits;
} Dispatch;

// An argument of a dispatch: a buffer from some byte on.
typedef struct {
    void *buffer;
    uint64_t offset;
} Slice;

@interface ObeliskDevice : NSObject
@property(nonatomic) id<MTLDevice> device;
@property(nonatomic) id<MTLCommandQueue> queue;
// All buffers that still exist. It does not keep them alive.
@property(nonatomic) NSHashTable<id<MTLBuffer>> *buffers;
// Keeps the buffers in memory between runs, while there were any lately.
@property(nonatomic) dispatch_source_t timer;
@property(nonatomic) CFAbsoluteTime last_run;
@end
@implementation ObeliskDevice
- (void)dealloc {
    if (_timer != nil) dispatch_source_cancel(_timer);
}
@end

// A run that was started.
@interface ObeliskRun : NSObject
@property(nonatomic) id<MTLCommandBuffer> commands;
// When each dispatch began and ended, if it was started with timestamps.
@property(nonatomic) id<MTLCounterSampleBuffer> timestamps;
@end
@implementation ObeliskRun
@end

static void write_error(char *error, NSString *message) {
    strlcpy(error, message.UTF8String ?: "unknown error", ERROR_BYTES);
}

// =======================================================================
// Device
// =======================================================================

EXPORT void *obelisk_open(char *error) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            write_error(error, @"this machine has no GPU that Metal can use");
            return NULL;
        }
        if (![device supportsFamily:MTLGPUFamilyApple9]) {
            write_error(error, @"the GPU is older than family Apple9 (M3), for which kernels are emitted");
            return NULL;
        }
        ObeliskDevice *opened = [ObeliskDevice new];
        opened.device = device;
        opened.queue = [device newCommandQueue];
        opened.buffers = [NSHashTable weakObjectsHashTable];
        if (opened.queue == nil) {
            write_error(error, @"cannot create a command queue");
            return NULL;
        }
        return (void *)CFBridgingRetain(opened);
    }
}

EXPORT void obelisk_release(void *object) {
    @autoreleasepool {
        CFBridgingRelease(object);
    }
}

EXPORT void obelisk_device_name(void *device, char *name, size_t size) {
    strlcpy(name, ((__bridge ObeliskDevice *)device).device.name.UTF8String, size);
}

// The number of GPU cores, or 0 if the system does not say.
EXPORT uint32_t obelisk_num_cores(void) {
    uint32_t cores = 0;
    io_service_t gpu =
        IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (gpu != IO_OBJECT_NULL) {
        CFTypeRef count =
            IORegistryEntryCreateCFProperty(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (count != NULL) {
            if (CFGetTypeID(count) == CFNumberGetTypeID()) {
                CFNumberGetValue(count, kCFNumberSInt32Type, &cores);
            }
            CFRelease(count);
        }
        IOObjectRelease(gpu);
    }
    return cores;
}

// =======================================================================
// Kernels and Buffers
// =======================================================================

// Compiles `source` and stores a pipeline for each of the `count` kernels `names`.
EXPORT int obelisk_compile(
    void *device, const char *source, const char *const *names, uint32_t count, void **pipelines,
    char *error
) {
    @autoreleasepool {
        id<MTLDevice> gpu = ((__bridge ObeliskDevice *)device).device;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_2;
        // The default assumes that there are no infinities, which the running softmax begins with, and
        // reorders sums.
        options.mathMode = MTLMathModeSafe;
        NSError *failure = nil;
        id<MTLLibrary> library = [gpu newLibraryWithSource:@(source) options:options error:&failure];
        if (library == nil) {
            write_error(error, failure.localizedDescription);
            return 1;
        }
        for (uint32_t i = 0; i < count; ++i) {
            MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = [library newFunctionWithName:@(names[i])];
            descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            id<MTLComputePipelineState> pipeline =
                [gpu newComputePipelineStateWithDescriptor:descriptor
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&failure];
            if (pipeline == nil || pipeline.threadExecutionWidth != LANES) {
                NSString *why = pipeline == nil ? failure.localizedDescription
                                                : @"its SIMD groups do not have 32 threads";
                write_error(error, [NSString stringWithFormat:@"kernel `%s`: %@", names[i], why]);
                for (uint32_t j = 0; j < i; ++j) CFBridgingRelease(pipelines[j]);
                return 1;
            }
            pipelines[i] = (void *)CFBridgingRetain(pipeline);
        }
        return 0;
    }
}

EXPORT uint32_t obelisk_max_threads(void *pipeline) {
    return (uint32_t)((__bridge id<MTLComputePipelineState>)pipeline).maxTotalThreadsPerThreadgroup;
}

// Allocates `bytes` zeros that the CPU and the GPU share. Metal orders command buffers that access the
// same buffer, except one that is `constant`: no kernel may write to that once two runs overlap.
EXPORT void *obelisk_add_buffer(void *device, size_t bytes, int constant, char *error) {
    @autoreleasepool {
        ObeliskDevice *opened = (__bridge ObeliskDevice *)device;
        MTLResourceOptions options = MTLResourceStorageModeShared;
        if (constant) options |= MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buffer = [opened.device newBufferWithLength:MAX(bytes, 16) options:options];
        if (buffer == nil) {
            write_error(error, [NSString stringWithFormat:@"cannot allocate %zu bytes", bytes]);
            return NULL;
        }
        @synchronized(opened) {
            [opened.buffers addObject:buffer];
        }
        return (void *)CFBridgingRetain(buffer);
    }
}

// Where the GPU finds the buffer.
EXPORT uint64_t obelisk_gpu_address(void *buffer) {
    return ((__bridge id<MTLBuffer>)buffer).gpuAddress;
}

EXPORT void *obelisk_contents(void *buffer) {
    return ((__bridge id<MTLBuffer>)buffer).contents;
}

// =======================================================================
// Runs
// =======================================================================

// A run without dispatches that uses all buffers.
static void touch_buffers(ObeliskDevice *opened) {
    // With more than fits, models would push each other out.
    if (opened.device.currentAllocatedSize > opened.device.recommendedMaxWorkingSetSize) return;
    NSArray<id<MTLBuffer>> *buffers = opened.buffers.allObjects;
    NSUInteger count = buffers.count;
    if (count == 0) return;
    __unsafe_unretained id<MTLResource> *resources =
        (__unsafe_unretained id<MTLResource> *)calloc(count, sizeof(id));
    [buffers getObjects:(__unsafe_unretained id<MTLBuffer> *)resources range:NSMakeRange(0, count)];
    id<MTLCommandBuffer> commands = [opened.queue commandBuffer];
    // With a serial encoder, the default, this has no effect. We found that by trying and do not know why.
    id<MTLComputeCommandEncoder> encoder =
        [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder useResources:resources count:count usage:MTLResourceUsageRead];
    [encoder endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)buffers;
    }];
    [commands commit];
    free(resources);
}

// Notes that there is a run, and keeps the buffers in memory for KEEP_SECONDS after the last one.
//
// About a second after the last run, macOS makes the memory of a model available to others, and the next run
// has to wait until it is the GPU's again: 50 ms for the 2.5 GB of Llama 3.2 1B, and 180 ms for GPT-OSS 20B.
// An empty run each second prevents that. Each takes less than 2 ms. Residency sets did not help.
enum { TOUCH_SECONDS = 1, KEEP_SECONDS = 180 };

static void keep_buffers(ObeliskDevice *opened) {
    @synchronized(opened) {
        opened.last_run = CFAbsoluteTimeGetCurrent();
        if (opened.timer != nil) return;
        dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue);
        const uint64_t period = TOUCH_SECONDS * NSEC_PER_SEC;
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, period), period, period / 10);
        __weak ObeliskDevice *weak = opened;
        dispatch_source_set_event_handler(timer, ^{
            @autoreleasepool {
                ObeliskDevice *device = weak;
                if (device == nil) return;
                @synchronized(device) {
                    const CFAbsoluteTime idle = CFAbsoluteTimeGetCurrent() - device.last_run;
                    if (idle > KEEP_SECONDS) {
                        dispatch_source_cancel(device.timer);
                        device.timer = nil;
                    } else if (idle > TOUCH_SECONDS / 2.0) {
                        touch_buffers(device);
                    }
                }
            }
        });
        opened.timer = timer;
        dispatch_resume(timer);
    }
}

static void encode(id<MTLComputeCommandEncoder> encoder, const Dispatch *dispatch, const Slice *args) {
    [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)dispatch->pipeline];
    for (uint32_t i = 0; i < dispatch->num_args; ++i) {
        const Slice arg = args[dispatch->first_arg + i];
        [encoder setBuffer:(__bridge id<MTLBuffer>)arg.buffer offset:arg.offset atIndex:i];
    }
    if (dispatch->threadgroup_bytes != 0) {
        [encoder setThreadgroupMemoryLength:dispatch->threadgroup_bytes atIndex:0];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(dispatch->threadgroups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(dispatch->threads, 1, 1)];
}

// Starts `count` dispatches after the runs before. `args` has the arguments of all of them.
//
// The `kept` buffers are what kernels reach through addresses in other buffers. Metal does not see
// those, so the run declares them. Then Metal also orders this run and others that use them.
//
// A residency set for the queue, which would need no list for each run, is not enough. With it, after
// about two seconds of runs that took 160 ms each, kernels read only zeros from these buffers and took
// five times as long, for the rest of the process. We found that by trying and do not know why.
//
// With `timed`, each dispatch gets an encoder of its own and runs alone, because Metal reports
// times only for those. That takes longer.
EXPORT void *obelisk_start(
    void *device, const Dispatch *dispatches, uint32_t count, const Slice *args,
    void *const *kept, uint32_t num_kept, int timed, char *error
) {
    @autoreleasepool {
        ObeliskDevice *opened = (__bridge ObeliskDevice *)device;
        ObeliskRun *run = [ObeliskRun new];
        // This keeps the buffers and pipelines alive until the GPU is done, also when Python drops them.
        run.commands = [opened.queue commandBuffer];
        if (timed) {
            MTLCounterSampleBufferDescriptor *descriptor = [MTLCounterSampleBufferDescriptor new];
            for (id<MTLCounterSet> set in opened.device.counterSets) {
                if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) descriptor.counterSet = set;
            }
            descriptor.storageMode = MTLStorageModeShared;
            descriptor.sampleCount = 2 * count;
            NSError *failure = nil;
            run.timestamps = [opened.device newCounterSampleBufferWithDescriptor:descriptor
                                                                           error:&failure];
            if (run.timestamps == nil) {
                write_error(error, failure.localizedDescription);
                return NULL;
            }
            for (uint32_t i = 0; i < count; ++i) {
                MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
                pass.sampleBufferAttachments[0].sampleBuffer = run.timestamps;
                pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i;
                pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
                id<MTLComputeCommandEncoder> encoder =
                    [run.commands computeCommandEncoderWithDescriptor:pass];
                encode(encoder, &dispatches[i], args);
                [encoder endEncoding];
            }
        } else {
            id<MTLComputeCommandEncoder> encoder =
                [run.commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (num_kept != 0) {
                [encoder useResources:(const id<MTLResource> *)(void *)kept
                                count:num_kept
                                usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
            for (uint32_t i = 0; i < count; ++i) {
                if (dispatches[i].waits) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode(encoder, &dispatches[i], args);
            }
            [encoder endEncoding];
        }
        if (num_kept != 0) {
            NSArray *alive = [NSArray arrayWithObjects:(const id *)(void *)kept count:num_kept];
            [run.commands addCompletedHandler:^(id<MTLCommandBuffer> commands) {
                (void)alive;
            }];
        }
        [run.commands commit];
        keep_buffers(opened);
        return (void *)CFBridgingRetain(run);
    }
}

// Waits for a run and stores when the GPU began and ended it, in seconds.
EXPORT int obelisk_wait(void *run, double *times, char *error) {
    @autoreleasepool {
        id<MTLCommandBuffer> commands = ((__bridge ObeliskRun *)run).commands;
        [commands waitUntilCompleted];
        if (commands.status == MTLCommandBufferStatusError) {
            write_error(error, commands.error.localizedDescription);
            return 1;
        }
        times[0] = commands.GPUStartTime;
        times[1] = commands.GPUEndTime;
        return 0;
    }
}

// Stores when each dispatch of a timed run began and ended, in nanoseconds.
EXPORT int obelisk_timestamps(void *run, uint64_t *times, uint32_t count, char *error) {
    @autoreleasepool {
        id<MTLCounterSampleBuffer> samples = ((__bridge ObeliskRun *)run).timestamps;
        NSData *data = [samples resolveCounterRange:NSMakeRange(0, 2 * count)];
        if (data == nil || data.length < 2 * count * sizeof(MTLCounterResultTimestamp)) {
            write_error(error, @"the run has no timestamps");
            return 1;
        }
        const MTLCounterResultTimestamp *results = data.bytes;
        for (uint32_t i = 0; i < 2 * count; ++i) times[i] = results[i].timestamp;
        return 0;
    }
}
