#pragma once

#include "likelihood_api.h"

#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

class PhyloTree;
class PhyloNeighbor;
class PhyloNode;

bool iqtreeCudaSelected();
void iqtreeCudaInvalidate();
bool tryIqtreeCudaBranch(PhyloTree &tree, PhyloNeighbor *edge, PhyloNode *dad, IqGpuResult &result);

inline bool cuda_option_enabled(const char *name) {
    const char *value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

bool iqtreeCudaWorkloadAllowed(PhyloTree *tree, bool streamed = false);

template<class T>
bool iqtreeCudaResize(std::vector<T> &buffer, std::size_t size) {
    try {
        buffer.resize(size);
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    } catch (const std::length_error &) {
        return false;
    }
}
