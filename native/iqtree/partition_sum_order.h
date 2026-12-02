#pragma once

#include <cstdlib>
#include <cstring>

inline bool useOrderedPartitionSums() {
    static const bool enabled = [] {
        const char *value = std::getenv("IQTREE_PARTITION_ORDERED_SUM");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
