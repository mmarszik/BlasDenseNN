#include "src/misc/rnd.h"
#include "network.h"


namespace BDNN {

Network::Network(
    const std::vector<TSize>& lSizes,
    CSize maxBatchSize,
    CSize maxThreads,
    const ACT_F actF
) : maxBatchSize(maxBatchSize)
  , maxThreads(maxThreads)
  , inpSize( lSizes[0] )
  , actF(actF)
{
    for( TSize layerNo=0 ; layerNo+1<lSizes.size() ; layerNo++ ) {
        CSize inpSize = lSizes[layerNo+0];
        CSize outSize = lSizes[layerNo+1];
        const ACT_F _actF = layerNo+2 < lSizes.size() ? actF : ACT_F::LIN;
        this->layers.emplace_back(
            new DenseLayer( inpSize , outSize, maxBatchSize, maxThreads, _actF , layerNo  )
        );
    }
}

void Network::uniformRnd( CSize rndSeed, CFloat min, CFloat max, const bool zeroBiases) {
    TRnd rnd(rndSeed);
    for( DenseLayer *l : layers ) {
        l->uniformRnd(rnd,min,max,zeroBiases);
    }
}

TFloat Network::forwardOne( CFloat* input ) {
    for( DenseLayer *l : layers ) {
        input = l->forward( input , 1 , 0 );
    }
    return *input;
}

void Network::backwardOne( CFloat* dY ) {
    for( TSize i=layers.size() ; i-- ; ) {
        dY = layers[i]->backward( dY , 1 , 0 );
    }
}

void Network::gradientOne( CFloat* inputOut ) {
    CFloat y = forwardOne( inputOut );
    CFloat dy = y - inputOut[inpSize];
    zeroGradient();
    backwardOne( &dy );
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
