#include <vector>

#include "defs.h"
#include "src/misc/rnd.h"


namespace BDNN {

class DenseLayer {
public:

    CSize inpSize, outSize;
    TFloat *const weights;
    TFloat *const bias;
    TFloat *mW, *vW, *mB, *vB;
    const ACT_F actF;
    CSize layerNo;

    // by threads
    std::vector<CFloat*> lastInput; // wskaźnik na wejście z forward()
    std::vector<TFloat*> buffer;    // [maxBatchSize x outSize]
    std::vector<TFloat*> gradsW;    // [inpSize x outSize] gradienty wag per wątek
    std::vector<TFloat*> gradsB;    // [outSize] gradienty biasów per wątek
    std::vector<TFloat*> dX;        // [maxBatchSize x inpSize] gradient do poprzedniej warstwy


public:
    DenseLayer(
        CSize inpSize,
        CSize outSize,
        CSize uBatchSize,
        CSize batchChunks,
        const ACT_F act,
        CSize layerNo
    );

    ~DenseLayer();

    CFloat *forward(CFloat* const input, CSize uBatchSize, CSize chunk);
    CFloat *backward(CFloat *dY, CSize uBatchSize, CSize chunk);
    void zeroGrads();
    void sumGrads();

    void uniformRnd(TRnd& rnd, CFloat min, CFloat max, CFloat minB, CFloat maxB);

    void printParams() const;
    void printGradient() const;

    void adamStep(
        CSize stepNo,
        CSize batchesNumber,
        CFloat lr = 0.001f,
        CFloat beta1 = 0.9f,
        CFloat beta2 = 0.999f,
        CFloat eps = 1e-8f
    );

    void resetAdam();

    //static void runGradientCheck();


};


}


#ifdef UNDEFINED

class DenseLayer {
    enum class ACT {
        RELU,
        LRELU,
        LIN
    };

    CSize inpSize, outSize;
    TFloat *const weights;
    TFloat *const bias;
    const ACT act;
    CSize layerNo;

    //by threads
    std::vector<CFloat*> lastInput; //copy of last input
    std::vector<TFloat*> buffer;    //
    std::vector<TFloat*> gradsW; //weights gradients by threads
    std::vector<TFloat*> gradsB; //biases gradients by threads
    std::vector<TFloat*> dX;     //[B x inpSize]  gradient przekazywany do poprzedniej warstwy


public:

    DenseLayer(
        CSize inpSize,
        CSize outSize,
        CSize maxBatchSize,
        CSize maxThreads,
        const ACT act,
        CSize layerNo
        )
        : inpSize(inpSize)
        , outSize(outSize)
        , weights( aalloc(outSize*inpSize) )
        , bias( aalloc(outSize) )
        , act(act)
        , layerNo(layerNo)
    {
        for( TSize i=0 ; i<maxThreads ; i++ ) {
            lastInput.emplace_back( nullptr );
            buffer.emplace_back( aalloc(outSize*maxBatchSize) );
            dX.emplace_back( aalloc(outSize*maxBatchSize) );
            gradsW.emplace_back( aalloc(outSize*inpSize) );
            gradsB.emplace_back( aalloc(outSize) );
        }
    }
    ~DenseLayer() {
        afree(weights);
        afree(bias);
        for( TSize i=0 ; i<lastInput.size() ; i++ ) {
            afree( buffer[i] );
            afree( dX[i] );
            afree( gradsW[i] );
            afree( gradsB[i] );
        }
    }

    CFloat *forward(CFloat* const input, CSize batchSize, CSize threadNum ) {
        lastInput[threadNum] = input; // zapamiętany wskaźnik na wejście z forward()
        TFloat *const buffer = this->buffer[threadNum];

        //GEMM( CblasNoTrans,CblasNoTrans, batchSize, outSize, inpSize, input, weights, buffer );
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, batchSize, outSize, inpSize, 1.0f, input, inpSize, weights, outSize, 0.0f, buffer , outSize);

        for( TSize i=0 ; i<batchSize ; i++ ) {
#pragma omp simd
            for( TSize j=0 ; j<outSize ; j++ ) {
                buffer[i*outSize+j] += bias[j];
            }
        }

        if( act == ACT::LRELU ) {
#pragma omp simd
            for( TSize i=0 ; i<batchSize*outSize ; i++ ) {
                if( buffer[i] < 0 ) { buffer[i] *= NEGATIVE_SLOP; }
            }
        } else if( act == ACT::RELU ) {
#pragma omp simd
            for( TSize i=0 ; i<batchSize*outSize ; i++ ) {
                if( buffer[i] < 0 ) { buffer[i] = 0; }
            }
        } else if( act == ACT::LIN ) {

        } else {
            assert( false );
        }

        return buffer; // zwracamy gotowe wyjście dla kolejnej warstwy
    }

    CFloat *backward(CFloat *dY, CSize batchSize, CSize threadNum) {

        TFloat *const buffer = this->buffer[threadNum]; // możemy bezpiecznie nadpisać bufor output, bo nie będzie już potrzebny!
        TFloat *const gradsB = this->gradsB[threadNum];
        TFloat *const gradsW = this->gradsW[threadNum];
        CFloat *const lastInput = this->lastInput[threadNum];
        TFloat *const dX = this->dX[threadNum];

        // 1. Pochodna ReLU i LReLU w miejscu: dla ReLU pochodna to 1 gdy Y > 0, inaczej 0!
        // Uwaga: Y zawiera już wynik po ReLU, więc Y > 0 jest równoważne Z > 0!
        if( act == ACT::LRELU ) {
#pragma omp simd
            for( TSize i=0 ; i<batchSize*outSize ; i++ ) {
                buffer[i] = ( buffer[i] > 0 ? 1 : NEGATIVE_SLOP ) * dY[i];
            }
        } else if( act == ACT::RELU ) {
#pragma omp simd
            for( TSize i=0 ; i<batchSize*outSize ; i++ ) {
                buffer[i] = buffer[i] > 0 ? dY[i] : 0;
            }
        } else if( act == ACT::LIN ) {
#pragma omp simd
            for( TSize i=0 ; i<batchSize*outSize ; i++ ) {
                buffer[i] = dY[i];
            }
        } else {
            assert( false );
        }

        // 2. dW = last_X^T * dZ
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, inpSize, outSize, batchSize, 1.0f, lastInput, inpSize, buffer, outSize, 0.0f, gradsW, outSize);


        for(TSize b = 0; b < batchSize; ++b) {
            CFloat *const row = buffer + b * outSize;
#pragma omp simd
            for(TSize o = 0; o < outSize; ++o) {
                gradsB[o] += row[o];
            }
        }

        // 4. dX = dZ * W^T (pomijamy w pierwszej warstwie, bo przed nią nie ma już warstw)
        if( layerNo > 0 ) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, batchSize, inpSize, outSize, 1.0f, buffer, outSize, weights, outSize, 0.0f, dX, inpSize);
        }

        return dX;
    }

    void zeroGrads() {
        for( TSize i=0 ; i<gradsW.size() ; i++ ) {
            std::fill( gradsW[i] , gradsW[i] + inpSize*outSize , 0 );
            std::fill( gradsB[i] , gradsB[i] + outSize , 0 );
        }
    }

};

#endif
