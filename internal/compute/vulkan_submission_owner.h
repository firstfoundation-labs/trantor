#ifndef TRANTOR_VULKAN_SUBMISSION_OWNER_H
#define TRANTOR_VULKAN_SUBMISSION_OWNER_H

namespace trantor::vulkan::submission {

constexpr int kSuccess = 0;
constexpr int kErrorUnknown = -13;

inline int normalizeStatus(int r) {
    return r < kSuccess ? r : kErrorUnknown;
}

inline bool mayRetainCompleted(bool batching, bool isActiveBatchCommand, bool quarantined, bool slotOccupied) {
    return batching && isActiveBatchCommand && !quarantined && !slotOccupied;
}

template <class Device, class Pool>
inline bool slotOwnedBy(Device slotDevice, Pool slotPool, Device device, Pool pool) {
    return slotDevice == device && slotPool == pool;
}

}  // namespace trantor::vulkan::submission

#endif
