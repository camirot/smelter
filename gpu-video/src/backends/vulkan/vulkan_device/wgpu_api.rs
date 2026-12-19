use std::ffi::CStr;
use std::sync::{Arc, OnceLock};

use ash::vk;
use wgpu::hal::vulkan::Api as VkApi;

use crate::{
    EncodedOutputChunk, OutputFrame, VideoDecoderError, VideoDeviceInitError, VideoEncoderError,
    VideoTexture, WgpuInitError, WgpuTexturesDecoderH264,
    backends::{
        WgpuBackend,
        vulkan::{
            AsyncVulkanEncoder, VulkanAdapter, VulkanBackend, VulkanDevice, VulkanDeviceInitError,
            VulkanEncoderError,
            vulkan_decoder::{VulkanDecoderError, decoders_h264::VulkanWgpuTexturesDecoderH264},
        },
    },
    device::{
        DecoderParameters, EncoderParametersH264, EncoderParametersH265, VideoDeviceDescriptor,
        WgpuVideoDeviceBackend,
    },
    global_registry::GlobalRegistry,
};

impl WgpuVideoDeviceBackend for VulkanDevice {
    fn create_wgpu_textures_decoder_h264(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: DecoderParameters,
        on_frame_callback: Box<dyn FnMut(OutputFrame<VideoTexture>) + Send>,
    ) -> Result<crate::WgpuTexturesDecoderH264, VideoDecoderError> {
        VulkanDevice::create_wgpu_textures_decoder_h264(
            self,
            wgpu_device,
            wgpu_queue,
            parameters,
            on_frame_callback,
        )
        .map_err(Into::into)
    }

    fn create_wgpu_textures_encoder_h264(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: EncoderParametersH264,
        on_chunk_callback: Box<dyn FnMut(EncodedOutputChunk<Vec<u8>>) + Send>,
    ) -> Result<crate::WgpuTexturesEncoderH264, VideoEncoderError> {
        VulkanDevice::create_wgpu_textures_encoder_h264(
            self,
            wgpu_device,
            wgpu_queue,
            parameters,
            on_chunk_callback,
        )
        .map_err(Into::into)
    }

    fn create_wgpu_textures_encoder_h265(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: EncoderParametersH265,
        on_chunk_callback: Box<dyn FnMut(EncodedOutputChunk<Vec<u8>>) + Send>,
    ) -> Result<crate::WgpuTexturesEncoderH265, VideoEncoderError> {
        VulkanDevice::create_wgpu_textures_encoder_h265(
            self,
            wgpu_device,
            wgpu_queue,
            parameters,
            on_chunk_callback,
        )
        .map_err(Into::into)
    }
}

impl VulkanDevice {
    /// # Safety
    /// See [`crate::register_wgpu_device`].
    pub(crate) unsafe fn from_wgpu(
        mut video_adapter: VulkanAdapter<'_>,
        wgpu_device: &wgpu::Device,
    ) -> Result<Arc<Self>, VideoDeviceInitError> {
        let hal_device = unsafe { wgpu_device.as_hal::<VkApi>() }
            .ok_or(VideoDeviceInitError::NotSuitableAdapter)?;
        if !hal_device
            .enabled_device_extensions()
            .contains(&vk::KHR_VIDEO_QUEUE_NAME)
        {
            return Err(VideoDeviceInitError::DeviceNotPrepared);
        }

        // Images are handed over to wgpu's queue, whichever family it was created in.
        video_adapter
            .queue_indices
            .graphics_transfer_compute
            .family_index = hal_device.queue_family_index() as usize;

        Self::from_raw_device(
            video_adapter,
            hal_device.raw_device().clone(),
            Some(Box::new(wgpu_device.clone())),
        )
        .map_err(Into::into)
    }

    pub(crate) fn create_and_register_wgpu(
        wgpu_adapter: &wgpu::Adapter,
        video_adapter: VulkanAdapter<'_>,
        desc: VideoDeviceDescriptor,
    ) -> Result<(wgpu::Device, wgpu::Queue), VulkanDeviceInitError> {
        let hal_adapter = unsafe { wgpu_adapter.as_hal::<VkApi>().unwrap() };

        let wgpu_queue_family_index = video_adapter
            .queue_indices
            .graphics_transfer_compute
            .family_index as u32;
        let mut required_extensions = video_adapter.required_extensions();

        let VideoDeviceDescriptor {
            wgpu_features,
            wgpu_experimental_features,
            wgpu_limits,
        } = desc;

        let transcoder_features = match cfg!(feature = "transcoder") {
            true => wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY,
            false => wgpu::Features::empty(),
        };
        let wgpu_features = wgpu_features
            | wgpu::Features::TEXTURE_FORMAT_NV12
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | transcoder_features;

        let mut wgpu_extensions = hal_adapter.required_device_extensions(wgpu_features);
        required_extensions.append(&mut wgpu_extensions);

        let mut wgpu_physical_device_features =
            hal_adapter.physical_device_features(&required_extensions, wgpu_features);

        let mut device_create_info = vk::DeviceCreateInfo::default();
        device_create_info = wgpu_physical_device_features.add_to_device_create(device_create_info);

        let video_device =
            Self::new_from_create_info(video_adapter, &required_extensions, device_create_info)?;

        let device_key_for_dropping = Arc::new(OnceLock::new());
        let device_key_for_dropping_clone = device_key_for_dropping.clone();

        let device_clone = video_device.device.clone();
        let wgpu_device = unsafe {
            hal_adapter
                .device_from_raw(
                    device_clone.device.clone(),
                    Some(Box::new(move || {
                        match device_key_for_dropping_clone.get() {
                            Some(key) => GlobalRegistry::unregister_device(key),
                            None => {
                                tracing::debug!(
                                    "Tried to drop device not registered in the global registry"
                                )
                            }
                        }

                        drop(device_clone);
                    })),
                    &required_extensions,
                    wgpu_features,
                    &wgpu_limits,
                    &wgpu::MemoryHints::default(),
                    wgpu_queue_family_index,
                    0,
                )
                .map_err(WgpuInitError::WgpuDeviceError)?
        };

        let (wgpu_device, wgpu_queue) = unsafe {
            wgpu_adapter
                .create_device_from_hal(
                    wgpu_device,
                    &wgpu::DeviceDescriptor {
                        label: Some("wgpu device created by the vulkan video decoder"),
                        memory_hints: wgpu::MemoryHints::default(),
                        required_limits: wgpu_limits,
                        required_features: wgpu_features,
                        trace: wgpu::Trace::Off,
                        experimental_features: wgpu_experimental_features,
                    },
                )
                .map_err(WgpuInitError::WgpuRequestDeviceError)?
        };

        let device_key = VulkanBackend.device_key_from_wgpu_device(&wgpu_device);
        device_key_for_dropping.set(device_key).unwrap();
        GlobalRegistry::register_device(device_key, video_device);

        Ok((wgpu_device, wgpu_queue))
    }

    pub fn create_wgpu_textures_decoder_h264(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: DecoderParameters,
        on_frame_callback: Box<dyn FnMut(OutputFrame<VideoTexture>) + Send>,
    ) -> Result<WgpuTexturesDecoderH264, VulkanDecoderError> {
        let backend = VulkanWgpuTexturesDecoderH264::new(
            Arc::new(self.decoding_device()?),
            parameters,
            wgpu_device,
            wgpu_queue,
            on_frame_callback,
            self.waiter_thread.clone(),
        )?;

        Ok(WgpuTexturesDecoderH264 {
            backend: Box::new(backend),
        })
    }

    pub fn create_wgpu_textures_encoder_h264(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: EncoderParametersH264,
        on_chunk_callback: Box<dyn FnMut(EncodedOutputChunk<Vec<u8>>) + Send>,
    ) -> Result<crate::WgpuTexturesEncoderH264, VulkanEncoderError> {
        let parameters = self.validate_and_fill_encoder_parameters(
            parameters.output_parameters,
            parameters.input_parameters.width,
            parameters.input_parameters.height,
            parameters.input_parameters.target_framerate,
            parameters.max_in_flight_submissions,
        )?;

        Ok(crate::WgpuTexturesEncoderH264 {
            wgpu_device,
            wgpu_queue,
            backend: Box::new(AsyncVulkanEncoder::new(
                Arc::new(self.encoding_device()?),
                parameters,
                on_chunk_callback,
                self.waiter_thread.clone(),
                true,
            )?),
        })
    }

    pub fn create_wgpu_textures_encoder_h265(
        self: Arc<Self>,
        wgpu_device: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        parameters: EncoderParametersH265,
        on_chunk_callback: Box<dyn FnMut(EncodedOutputChunk<Vec<u8>>) + Send>,
    ) -> Result<crate::WgpuTexturesEncoderH265, VulkanEncoderError> {
        let parameters = self.validate_and_fill_encoder_parameters(
            parameters.output_parameters,
            parameters.input_parameters.width,
            parameters.input_parameters.height,
            parameters.input_parameters.target_framerate,
            parameters.max_in_flight_submissions,
        )?;

        Ok(crate::WgpuTexturesEncoderH265 {
            wgpu_device,
            wgpu_queue,
            backend: Box::new(AsyncVulkanEncoder::new(
                Arc::new(self.encoding_device()?),
                parameters,
                on_chunk_callback,
                self.waiter_thread.clone(),
                true,
            )?),
        })
    }
}

/// Adds what video coding needs to a device that wgpu is about to create.
pub(crate) fn extend_device_create_info(
    video_adapter: VulkanAdapter<'_>,
    args: &mut wgpu::hal::vulkan::CreateDeviceCallbackArgs<'_, '_, '_>,
) {
    // Vulkan caps a family at far fewer queues than this.
    static PRIORITIES: [f32; 64] = [1.0; 64];

    let extensions: Vec<&'static CStr> = video_adapter.required_extensions();
    for extension in extensions {
        if !args.extensions.contains(&extension) {
            args.extensions.push(extension);
        }
    }

    for wanted in video_adapter.queue_indices.queue_create_infos() {
        let wanted = wanted.info();
        let count = (wanted.queue_count as usize).min(PRIORITIES.len());
        let info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(wanted.queue_family_index)
            .queue_priorities(&PRIORITIES[..count]);
        match args
            .queue_create_infos
            .iter_mut()
            .find(|existing| existing.queue_family_index == wanted.queue_family_index)
        {
            Some(existing) if existing.queue_count < info.queue_count => *existing = info,
            Some(_) => {}
            None => args.queue_create_infos.push(info),
        }
    }

    // The create info borrows these for a lifetime the caller picks, and a device is created
    // about once per process.
    let synchronization2 = Box::leak(Box::new(
        vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true),
    ));
    let video_maintenance1 = Box::leak(Box::new(
        vk::PhysicalDeviceVideoMaintenance1FeaturesKHR::default().video_maintenance1(true),
    ));
    *args.create_info = std::mem::take(args.create_info)
        .push_next(synchronization2)
        .push_next(video_maintenance1);
}
