//! Video coding on a device created by someone else, such as a game engine.

use crate::VideoDeviceInitError;
use crate::global_registry::{GlobalRegistry, VideoDeviceKey};

/// Keeps video coding enabled on a registered device. Coders that already exist keep working
/// after it is dropped, but no new ones can be created on the device.
#[must_use = "dropping it disables video coding on the device"]
pub struct VideoDeviceRegistration {
    #[cfg_attr(video_toolbox, expect(dead_code))]
    key: Option<VideoDeviceKey>,
}

impl Drop for VideoDeviceRegistration {
    fn drop(&mut self) {
        #[cfg(vulkan)]
        if let Some(key) = &self.key {
            GlobalRegistry::unregister_device(key);
        }
    }
}

/// Adds the extensions, features and queues video coding needs to a Vulkan device that wgpu is
/// about to create. Call it from the callback of
/// [`wgpu::hal::vulkan::Adapter::open_with_callback`], then register the device with
/// [`register_wgpu_device`].
///
/// The device must also be requested with [`wgpu::Features::TEXTURE_FORMAT_NV12`] and
/// [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`].
///
/// Leaves `args` untouched if the adapter has no video support.
#[cfg(vulkan)]
pub fn extend_vulkan_device_create_info(
    args: &mut wgpu::hal::vulkan::CreateDeviceCallbackArgs<'_, '_, '_>,
    adapter: &wgpu::hal::vulkan::Adapter,
) -> Result<(), VideoDeviceInitError> {
    use crate::backends::vulkan::{
        vulkan_adapter::with_vulkan_adapter_from_hal, vulkan_device::extend_device_create_info,
    };

    with_vulkan_adapter_from_hal(adapter, |video_adapter| {
        extend_device_create_info(video_adapter, args)
    })
    .ok_or(VideoDeviceInitError::NotSuitableAdapter)
}

/// Enables video coding on an existing wgpu device. Ownership is shared: its creator keeps using
/// it, and the registration holds a handle that keeps it alive.
///
/// # Safety
/// `device` and `queue` must come from `adapter`. On Vulkan, the device must have been created
/// with everything [`extend_vulkan_device_create_info`] adds.
pub unsafe fn register_wgpu_device(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<VideoDeviceRegistration, VideoDeviceInitError> {
    #[cfg(video_toolbox)]
    {
        use crate::backends::{
            WgpuBackend,
            video_toolbox::{VTBackend, VTDevice},
        };

        let _ = queue;
        VTBackend
            .retrieve_adapter_info(adapter)
            .ok_or(VideoDeviceInitError::NotSuitableAdapter)?;
        // Keyed by the GPU, which other wgpu devices share, so it is never removed.
        GlobalRegistry::register_device(
            VTBackend.device_key_from_wgpu_device(device),
            std::sync::Arc::new(VTDevice {}),
        );
        Ok(VideoDeviceRegistration { key: None })
    }
    #[cfg(vulkan)]
    {
        use crate::backends::{
            WgpuBackend,
            vulkan::{VulkanBackend, VulkanDevice, vulkan_adapter::with_vulkan_adapter_from_wgpu},
        };

        let required = wgpu::Features::TEXTURE_FORMAT_NV12
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        if !device.features().contains(required) {
            return Err(VideoDeviceInitError::DeviceNotPrepared);
        }
        let _ = queue;
        let video_device = with_vulkan_adapter_from_wgpu(adapter, |video_adapter| unsafe {
            VulkanDevice::from_wgpu(video_adapter, device)
        })
        .ok_or(VideoDeviceInitError::NotSuitableAdapter)??;

        let key = VulkanBackend.device_key_from_wgpu_device(device);
        let added = GlobalRegistry::register_device(key, video_device);
        Ok(VideoDeviceRegistration {
            key: added.then_some(key),
        })
    }
}
