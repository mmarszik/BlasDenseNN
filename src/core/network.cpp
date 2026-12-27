#include <cassert>
#include "src/misc/vector.h"

#include "src/misc/rnd.h"
#include "network.h"


namespace BDNN {

Network::Network(
    const std::vector<TSize>& lSizes,
    CSize maxBatchSize,
    CSize batchChunks,
    const ACT_F actF
) : maxBatchSize(maxBatchSize)
  , batchChunks(batchChunks)
  , inpSize(lSizes[0])
  , actF(actF)
{
    for( TSize layerNo=0 ; layerNo+1<lSizes.size() ; layerNo++ ) {
        CSize inpSize = lSizes[layerNo+0];
        CSize outSize = lSizes[layerNo+1];
        const ACT_F _actF = layerNo+2 < lSizes.size() ? actF : ACT_F::LIN;
        this->layers.emplace_back(
            new DenseLayer( inpSize , outSize, maxBatchSize, batchChunks, _actF , layerNo )
        );
    }
}

void Network::uniformRnd( const std::size_t rndSeed, CFloat min, CFloat max, CFloat minB, CFloat maxB) {
    TRnd rnd(rndSeed);
    for( DenseLayer *l : layers ) {
        l->uniformRnd(rnd,min,max,minB,maxB);
    }
}

TFloat Network::forwardOne( CFloat* input ) {
    for( DenseLayer *l : layers ) {
        input = l->forward( input , 1 , 0 );
    }
    return *input;
}

TFloat Network::forwardBatch( CFloat input[], CSize batchSize, CFloat target[], TFloat dY[] ) {
    static TVec<TFloat> VMSE;
    VMSE.clear();
    for( TSize i=0 ; i<batchChunks ; i++ ) {
        VMSE.emplace_back( 0 );
    }

    #pragma omp parallel for  schedule(dynamic,1)
    for( TSize chunk=0 ; chunk<batchChunks ; chunk++ ) {
        CSize startBatch = batchSize * (chunk+0) / batchChunks;
        CSize endBatch   = std::min( batchSize * (chunk+1) / batchChunks , batchSize );
        CSize uBatchSize = endBatch - startBatch;
        assert( uBatchSize <= maxBatchSize );
        CFloat *tmp = input + inpSize * startBatch;
        for( DenseLayer *l : layers ) {
            tmp = l->forward( tmp , uBatchSize , chunk );
        }
        for( TSize i=0 ; i<uBatchSize*outSize ; i++ ) {
            CFloat _dY = tmp[i] - target[i+startBatch*outSize];
            dY[i+startBatch*outSize] = _dY;
            VMSE[chunk] += _dY * _dY;
        }
    }

    TFloat MSE = 0;
    for( CFloat v : VMSE ) {
        MSE += v ;
    }
    return 0.5 * MSE;
}

void Network::backwardOne( CFloat dY[] ) {
    for( TSize i=layers.size() ; i-- ; ) {
        dY = layers[i]->backward( dY , 1 , 0 );
    }
}

void Network::backwardBatch( CFloat* dY, CSize batchSize ) {
    #pragma omp parallel for  schedule(dynamic,1)
    for( TSize chunk=0 ; chunk<batchChunks ; chunk++ ) {
        CSize startBatch = batchSize * (chunk+0) / batchChunks;
        CSize endBatch   = std::min( batchSize * (chunk+1) / batchChunks , batchSize );
        CSize uBatchSize = endBatch - startBatch;
        assert( uBatchSize <= maxBatchSize );
        CFloat *tmp = dY + outSize * startBatch;
        for( TSize i=layers.size() ; i-- ; ) {
            tmp = layers[i]->backward( tmp , uBatchSize , chunk );
        }
    }
}

void Network::resetAdam() {
    for( DenseLayer *l : layers) {
        l->resetAdam();
    }
}

TFloat Network::adamStep(
    CFloat* input,
    CFloat* targets,
    CSize batchSize,
    CSize stepNo,
    CSize batchesNumber,
    CFloat lr,
    CFloat beta1,
    CFloat beta2,
    CFloat eps
) {
    thread_local static TVec<TFloat> dY;
    dY.resize( batchSize * outSize );

    CFloat MSE = forwardBatch( input, batchSize , targets, dY.data() );
    zeroGradient();
    backwardBatch( dY.data(), batchSize );
    for( DenseLayer *l : layers ) {
        l->adamStep( stepNo, batchesNumber, lr , beta1, beta2, eps );
    }

    return MSE;
}


void Network::gradientOne( CFloat* inputOut ) {
    CFloat y = forwardOne( inputOut );
    CFloat dy = y - inputOut[inpSize];
    zeroGradient();
    backwardOne( &dy );
}


void Network::gradientBatch( CFloat* inp, CFloat* out, CSize batchSize ) {
    zeroGradient();

}

void Network::print() const {
    for( DenseLayer *l : layers ) {
        l->printParams();
    }
}

void Network::printGradient() const {
    for( DenseLayer *l : layers ) {
        l->printGradient();
    }
}

void Network::zeroGradient() {
    for( DenseLayer *l : layers ) {
        l->zeroGrads();
    }
}


Network::~Network() {
    for( DenseLayer *l : layers ) {
        delete l;
    }
}


}
