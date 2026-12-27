#pragma once

#include "dense_layer.h"

namespace BDNN {

class Network {
private:
    static constexpr TSize outSize = 1;

    std::vector<DenseLayer*> layers;
    CSize maxBatchSize; //micro batch size
    CSize batchChunks;
    CSize inpSize;
    const ACT_F actF;

public:
    Network(
        const std::vector<TSize>& lSizes,
        CSize maxBatchSize,
        CSize batchChunks,
        const ACT_F actF
    );
    ~Network();

    void uniformRnd(const std::size_t rndSeed, CFloat min, CFloat max, CFloat minB, CFloat maxB);
    TFloat forwardOne( CFloat* input );
    TFloat forwardBatch( CFloat input[], CSize batchSize, CFloat target[], TFloat dY[] );

    void backwardOne(CFloat dY[] );
    void backwardBatch( CFloat* dY, CSize batchSize );

    void gradientOne( CFloat* inputOut );

    void gradientBatch( CFloat* inp, CFloat* out, CSize batchSize );

    TFloat adamStep(
        CFloat* input,
        CFloat* targets,
        CSize batchSize,
        CSize stepNo,
        CSize batchesNumber,
        CFloat lr = 0.001f,
        CFloat beta1 = 0.9f,
        CFloat beta2 = 0.999f,
        CFloat eps = 1e-8f
    );
    void resetAdam();

    void print() const;
    void printGradient() const;
    void zeroGradient();

};

}
