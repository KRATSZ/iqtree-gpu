#pragma once

#include "likelihood_api.h"

class PhyloTree;
class PhyloNeighbor;
class PhyloNode;

bool iqtreeCudaSelected();
void iqtreeCudaInvalidate();
bool tryIqtreeCudaBranch(PhyloTree &tree, PhyloNeighbor *edge, PhyloNode *dad, IqGpuResult &result);
