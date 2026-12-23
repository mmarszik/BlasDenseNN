#pragma once

#include "dense_layer.h"

namespace BDNN {

class Network {
private:
    std::vector<DenseLayer*> layers;
    CSize maxBatchSize;
    CSize maxThreads;
    CSize inpSize;
    const ACT_F actF;

public:
    Network(
        const std::vector<TSize>& lSizes,
        CSize maxBatchSize,
        CSize maxThreads,
        const ACT_F actF
    );
    ~Network();

    void uniformRnd( CSize rndSeed, CFloat min, CFloat max, const bool zeroBiases);
    TFloat forwardOne( CFloat* input );
    void backwardOne( CFloat* dY );
    void gradientOne( CFloat* inputOut );

    void print() const;
    void printGradient() const;
    void zeroGradient();

};

}
