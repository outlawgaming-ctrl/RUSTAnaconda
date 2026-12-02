//! The two-queue sync test of §5 step 3, on Vulkan: the Vulkan half of the
//! test that settles §3's open decision (the D3D12 half is
//! `anaconda-d3d12`'s `tests/two_queue.rs`, with the same steps).
//!
//! One queue writes a buffer and signals a timeline semaphore; a second
//! queue waits on it, then copies the buffer out. The second queue's work
//! is submitted first, so the test fails if the wait does not hold it, and
//! the bytes read back must be the ones written. It skips, saying why, when
//! the machine has no Vulkan driver or no device with two queues: CI's
//! runners have none, so unlike the D3D12 half (WARP is on every Windows)
//! `ANACONDA_REQUIRE_GPU` does not make it fail. A comparison run must check
//! that it printed no "skipped" line.

use ash::vk;
use std::ffi::c_void;

/// Bytes copied: large enough that a copy not held by the wait would be
/// seen in flight.
const BYTES: u64 = 16 << 20;
/// The semaphore value the writing queue signals when its write is done.
const WRITTEN: u64 = 1;
/// The value the reading queue signals when its read is done.
const READ: u64 = 2;
/// How long the held reading queue is watched before the write is sent.
/// Not a timeout that lets work run: the test fails if the read lands in it.
const HELD_FOR_NS: u64 = 200_000_000;

/// The byte at `i` of the written pattern: not constant, so a partial or
/// shifted copy is seen.
fn pattern(i: usize) -> u8 {
    (i % 251) as u8
}

/// A device with two queues and timeline semaphores, and what it was made
/// from.
struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    /// (family, index) of the writing and the reading queue.
    writer: (u32, u32),
    reader: (u32, u32),
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Two queues on one device: a transfer-only family's and a graphics
/// family's when the device has both, else two queues of one family.
fn two_queues(families: &[vk::QueueFamilyProperties]) -> Option<((u32, u32), (u32, u32))> {
    let graphics = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))? as u32;
    let transfer = families.iter().position(|f| {
        f.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !f
                .queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    });
    match transfer {
        Some(t) => Some(((t as u32, 0), (graphics, 0))),
        None if families[graphics as usize].queue_count >= 2 => {
            Some(((graphics, 0), (graphics, 1)))
        }
        None => None,
    }
}

fn gpu() -> Result<Gpu, String> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .map_err(|e| format!("no Vulkan instance: {e}"))?;
    let picked = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| e.to_string())?
        .into_iter()
        .find_map(|p| {
            let families = unsafe { instance.get_physical_device_queue_family_properties(p) };
            let version = unsafe { instance.get_physical_device_properties(p) }.api_version;
            (version >= vk::API_VERSION_1_2)
                .then(|| two_queues(&families).map(|q| (p, q)))
                .flatten()
        });
    let Some((physical, (writer, reader))) = picked else {
        unsafe { instance.destroy_instance(None) };
        return Err("no Vulkan 1.2 device with two queues".into());
    };
    let priorities = [1.0f32, 1.0];
    let infos: Vec<_> = if writer.0 == reader.0 {
        vec![vk::DeviceQueueCreateInfo::default()
            .queue_family_index(writer.0)
            .queue_priorities(&priorities)]
    } else {
        [writer.0, reader.0]
            .iter()
            .map(|&f| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(f)
                    .queue_priorities(&priorities[..1])
            })
            .collect()
    };
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
    let create = vk::DeviceCreateInfo::default()
        .queue_create_infos(&infos)
        .push_next(&mut v12);
    let device = match unsafe { instance.create_device(physical, &create, None) } {
        Ok(d) => d,
        Err(e) => {
            unsafe { instance.destroy_instance(None) };
            return Err(format!("no Vulkan device: {e}"));
        }
    };
    Ok(Gpu {
        _entry: entry,
        instance,
        physical,
        device,
        writer,
        reader,
    })
}

impl Gpu {
    /// A buffer of `BYTES` shared by both queues' families, in memory with
    /// `wanted` properties, bound.
    fn buffer(
        &self,
        usage: vk::BufferUsageFlags,
        wanted: vk::MemoryPropertyFlags,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        let families = [self.writer.0, self.reader.0];
        let shared = families[0] != families[1];
        let info = vk::BufferCreateInfo::default().size(BYTES).usage(usage);
        let info = if shared {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
        } else {
            info.sharing_mode(vk::SharingMode::EXCLUSIVE)
        };
        unsafe {
            let buffer = self.device.create_buffer(&info, None).unwrap();
            let needs = self.device.get_buffer_memory_requirements(buffer);
            let types = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let kind = (0..types.memory_type_count)
                .find(|&i| {
                    needs.memory_type_bits & (1 << i) != 0
                        && types.memory_types[i as usize]
                            .property_flags
                            .contains(wanted)
                })
                .expect("a memory type for the buffer");
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind);
            let memory = self.device.allocate_memory(&alloc, None).unwrap();
            self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
            (buffer, memory)
        }
    }

    /// A recorded command buffer on `family` that copies all of `from` into
    /// `to`, with its pool.
    fn copy(
        &self,
        family: u32,
        to: vk::Buffer,
        from: vk::Buffer,
    ) -> (vk::CommandPool, vk::CommandBuffer) {
        unsafe {
            let pool = self
                .device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )
                .unwrap();
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc).unwrap()[0];
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            self.device
                .cmd_copy_buffer(cmd, from, to, &[vk::BufferCopy::default().size(BYTES)]);
            self.device.end_command_buffer(cmd).unwrap();
            (pool, cmd)
        }
    }

    /// Submits `cmd` on `queue`, after `semaphore` reaches `wait` if given,
    /// then signals `semaphore` with `signal`.
    fn submit(
        &self,
        queue: (u32, u32),
        cmd: vk::CommandBuffer,
        semaphore: vk::Semaphore,
        wait: Option<u64>,
        signal: u64,
    ) {
        let semaphores = [semaphore];
        let waits = [wait.unwrap_or(0)];
        let signals = [signal];
        let stages = [vk::PipelineStageFlags::TRANSFER];
        let cmds = [cmd];
        let mut values =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signals);
        if wait.is_some() {
            values = values.wait_semaphore_values(&waits);
        }
        let mut info = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .signal_semaphores(&semaphores);
        if wait.is_some() {
            info = info
                .wait_semaphores(&semaphores)
                .wait_dst_stage_mask(&stages);
        }
        let info = info.push_next(&mut values);
        unsafe {
            let q = self.device.get_device_queue(queue.0, queue.1);
            self.device
                .queue_submit(q, &[info], vk::Fence::null())
                .unwrap();
        }
    }

    /// Blocks until `semaphore` reaches `value` or `timeout_ns` passes.
    fn wait(
        &self,
        semaphore: vk::Semaphore,
        value: u64,
        timeout_ns: u64,
    ) -> Result<(), vk::Result> {
        let semaphores = [semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe { self.device.wait_semaphores(&info, timeout_ns) }
    }
}

#[test]
fn a_queue_waiting_on_another_runs_after_it() {
    let gpu = match gpu() {
        Ok(gpu) => gpu,
        Err(why) => {
            eprintln!("skipped: {why}");
            return;
        }
    };
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (upload, upload_memory) = gpu.buffer(vk::BufferUsageFlags::TRANSFER_SRC, host);
    let (shared, shared_memory) = gpu.buffer(
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    let (readback, readback_memory) = gpu.buffer(vk::BufferUsageFlags::TRANSFER_DST, host);
    let device = &gpu.device;
    unsafe {
        let mapped = device
            .map_memory(upload_memory, 0, BYTES, vk::MemoryMapFlags::empty())
            .unwrap();
        let bytes = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), BYTES as usize);
        bytes
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = pattern(i));
        device.unmap_memory(upload_memory);
    }
    let mut kind =
        vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
    let semaphore = unsafe {
        device.create_semaphore(
            &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
            None,
        )
    }
    .unwrap();
    let (write_pool, write) = gpu.copy(gpu.writer.0, shared, upload);
    let (read_pool, read) = gpu.copy(gpu.reader.0, readback, shared);

    // The reader first: it must wait for the writer's signal.
    gpu.submit(gpu.reader, read, semaphore, Some(WRITTEN), READ);
    assert_eq!(
        gpu.wait(semaphore, READ, HELD_FOR_NS),
        Err(vk::Result::TIMEOUT),
        "the read ran before the write was sent: the wait did not hold it"
    );
    assert_eq!(
        unsafe { device.get_semaphore_counter_value(semaphore) },
        Ok(0)
    );

    gpu.submit(gpu.writer, write, semaphore, None, WRITTEN);
    gpu.wait(semaphore, READ, u64::MAX).unwrap();

    unsafe {
        let mapped: *mut c_void = device
            .map_memory(readback_memory, 0, BYTES, vk::MemoryMapFlags::empty())
            .unwrap();
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES as usize);
        let wrong = bytes.iter().enumerate().position(|(i, &b)| b != pattern(i));
        device.unmap_memory(readback_memory);
        assert_eq!(wrong, None, "the bytes read back are not the ones written");

        device.destroy_command_pool(write_pool, None);
        device.destroy_command_pool(read_pool, None);
        device.destroy_semaphore(semaphore, None);
        for (b, m) in [
            (upload, upload_memory),
            (shared, shared_memory),
            (readback, readback_memory),
        ] {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
    }
}

#[test]
fn two_queues_are_picked_from_separate_families_or_one_with_two() {
    let family = |flags, count| vk::QueueFamilyProperties {
        queue_flags: flags,
        queue_count: count,
        ..Default::default()
    };
    let g = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let t = vk::QueueFlags::TRANSFER;
    assert_eq!(
        two_queues(&[family(g, 1), family(t, 1)]),
        Some(((1, 0), (0, 0)))
    );
    assert_eq!(two_queues(&[family(g, 2)]), Some(((0, 0), (0, 1))));
    assert_eq!(two_queues(&[family(g, 1)]), None);
    assert_eq!(two_queues(&[family(t, 1)]), None);
}
