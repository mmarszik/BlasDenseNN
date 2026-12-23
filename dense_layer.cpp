#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>

#include <cblas.h>

#include "aalloc.h"
#include "dense_layer.h"

namespace BDNN {

static void GEMM(CBLAS_TRANSPOSE TA, CBLAS_TRANSPOSE TB, CSize M, CSize N, CSize K, CFloat A[], CFloat B[], TFloat C[], TFloat beta) {
    const int lda = (TA == CblasNoTrans) ? K : M;
    const int ldb = (TB == CblasNoTrans) ? N : K;
    cblas_sgemm(CblasRowMajor, TA, TB, M, N, K, 1.0f, A, lda, B, ldb, beta, C, N);
}

DenseLayer::DenseLayer(CSize inpSize, CSize outSize, CSize maxBatchSize, CSize maxThreads, const ACT_F act, CSize layerNo)
    : inpSize(inpSize)
    , outSize(outSize)
    , weights(aalloc(inpSize * outSize))
    , bias(aalloc(outSize))
    , actF(act)
    , layerNo(layerNo)
{
    for (TSize i = 0; i < maxThreads; i++) {
        lastInput.emplace_back(nullptr);
        buffer.emplace_back(aalloc(outSize * maxBatchSize));
        dX.emplace_back(aalloc(inpSize * maxBatchSize));
        gradsW.emplace_back(aalloc(inpSize * outSize));
        gradsB.emplace_back(aalloc(outSize));
    }
    zeroGrads();
}

DenseLayer::~DenseLayer() {
    afree(weights);
    afree(bias);
    for (TSize i = 0; i < lastInput.size(); i++) {
        afree(buffer[i]);
        afree(dX[i]);
        afree(gradsW[i]);
        afree(gradsB[i]);
    }
}

CFloat *DenseLayer::forward(CFloat * const input, CSize batchSize, CSize threadNum) {
    lastInput[threadNum] = input;
    TFloat *const buf = this->buffer[threadNum];

    GEMM(CblasNoTrans, CblasNoTrans, batchSize, outSize, inpSize, input, weights, buf, 0.0f);

    for (TSize i = 0; i < batchSize; i++) {
#pragma omp simd
        for (TSize j = 0; j < outSize; j++) {
            buf[i * outSize + j] += bias[j];
        }
    }

    const TSize total = batchSize * outSize;
    if (actF == ACT_F::LRELU) {
#pragma omp simd
        for (TSize i = 0; i < total; i++) {
            if (buf[i] < 0) { buf[i] *= NEGATIVE_SLOP; }
        }
    } else if (actF == ACT_F::RELU) {
#pragma omp simd
        for (TSize i = 0; i < total; i++) {
            if (buf[i] < 0) { buf[i] = 0; }
        }
    } else if (actF != ACT_F::LIN) {
        assert(false);
    }

    return buf;
}

CFloat *DenseLayer::backward(CFloat *dY, CSize batchSize, CSize threadNum) {
    TFloat *const buf = this->buffer[threadNum];
    TFloat *const gB = this->gradsB[threadNum];
    TFloat *const gW = this->gradsW[threadNum];
    CFloat *const xIn = this->lastInput[threadNum];
    TFloat *const dxOut = this->dX[threadNum];

    CFloat *dZ = buf;
    const TSize total = batchSize * outSize;

    // 1. Pochodna funkcji aktywacji
    if (actF == ACT_F::LRELU) {
#pragma omp simd
        for (TSize i = 0; i < total; i++) {
            buf[i] = (buf[i] > 0 ? 1.0f : NEGATIVE_SLOP) * dY[i];
        }
    } else if (actF == ACT_F::RELU) {
#pragma omp simd
        for (TSize i = 0; i < total; i++) {
            buf[i] = (buf[i] > 0) ? dY[i] : 0.0f;
        }
    } else if (actF == ACT_F::LIN) {
        dZ = dY; // Brak zbędnego kopiowania dla warstwy liniowej
    } else {
        assert(false);
    }

    // 2. dW += last_X^T * dZ (beta = 1.0f akumuluje gradienty aż do zeroGrads)
    GEMM(CblasTrans, CblasNoTrans, inpSize, outSize, batchSize, xIn, dZ, gW, 1.0f);

    // 3. db += sum_b(dZ)
    for (TSize b = 0; b < batchSize; ++b) {
        CFloat *const row = dZ + b * outSize;
#pragma omp simd
        for (TSize o = 0; o < outSize; ++o) {
            gB[o] += row[o];
        }
    }

    // 4. dX = dZ * W^T
    if (layerNo > 0) {
        GEMM(CblasNoTrans, CblasTrans, batchSize, inpSize, outSize, dZ, weights, dxOut, 0.0f);
    }

    return dxOut;
}

void DenseLayer::zeroGrads() {
    for (TSize i = 0; i < gradsW.size(); i++) {
        std::fill(gradsW[i], gradsW[i] + inpSize * outSize, 0.0f);
        std::fill(gradsB[i], gradsB[i] + outSize, 0.0f);
    }
}

void DenseLayer::uniformRnd( TRnd& rnd, CFloat min, CFloat max, const bool zeroBiases) {
    std::uniform_real_distribution d(min,max);
    for( TSize i=0 ; i<inpSize*outSize ; i++ ) {
        weights[i] = d(rnd);
    }
    for( TSize i=0 ; i<outSize ; i++ ) {
        bias[i] = zeroBiases ? 0 : d(rnd);
    }
}


void DenseLayer::printParams() const {
    const char* actName = (actF == ACT_F::RELU)  ? "ReLU" : (actF == ACT_F::LRELU) ? "LReLU" : "LIN";

    std::printf("=== DenseLayer #%zu (%zu -> %zu, act: %s) ===\n",
                static_cast<size_t>(layerNo),
                static_cast<size_t>(inpSize),
                static_cast<size_t>(outSize),
                actName);


    // Nagłówek kolumn (każda kolumna to jeden neuron wyjściowy)
    std::printf("              |");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf("   N%-8zu|", static_cast<size_t>(o));
    }
    std::printf("\n");

    // Linia oddzielająca
    std::printf("--------------+");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf("--------------+");
    }
    std::printf("\n");

    const char sep = ' ';

    // Wiersze wag (wejścia -> neurony)
    for (TSize i = 0; i < inpSize; ++i) {
        std::printf("In_%-3zu      ", static_cast<size_t>(i) );
        for (TSize o = 0; o < outSize; ++o) {
            std::printf(" %+12.9f %c", static_cast<double>(weights[i * outSize + o]) , sep );
        }
        std::printf("\n");
    }


    // Wiersz biasów (po jednym dla każdego neuronu w kolumnie)
    std::printf("Bias        ");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf(" %+12.9f %c", static_cast<double>(bias[o]), sep);
    }
    std::printf("\n\n");
}


void DenseLayer::printGradient() const {
    const char* actName = (actF == ACT_F::RELU)  ? "ReLU" : (actF == ACT_F::LRELU) ? "LReLU" : "LIN";

    std::printf("=== DenseLayer #%zu (%zu -> %zu, act: %s) ===\n",
                static_cast<size_t>(layerNo),
                static_cast<size_t>(inpSize),
                static_cast<size_t>(outSize),
                actName);


    // Nagłówek kolumn (każda kolumna to jeden neuron wyjściowy)
    std::printf("            |");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf("     N%-8zu|", static_cast<size_t>(o));
    }
    std::printf("\n");

    // Linia oddzielająca
    std::printf("------------+");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf("--------------+");
    }
    std::printf("\n");

    CSize zeroThread = 0;
    const char sep = ' ';
    TFloat *gW = &gradsW[zeroThread][0];

    // Wiersze wag (wejścia -> neurony)
    for (TSize i = 0; i < inpSize; ++i) {
        std::printf("In_%-3zu      ", static_cast<size_t>(i) );
        for (TSize o = 0; o < outSize; ++o) {
            std::printf(" %+12.9f %c", static_cast<double>(gW[i * outSize + o]) , sep );
        }
        std::printf("\n");
    }


    TFloat *gB = &gradsB[zeroThread][0];
    // Wiersz biasów (po jednym dla każdego neuronu w kolumnie)
    std::printf("Bias        ");
    for (TSize o = 0; o < outSize; ++o) {
        std::printf(" %+12.9f %c", static_cast<double>(gB[o]), sep);
    }
    std::printf("\n\n");
}


/*
void DenseLayer::applyGrads(CSize totalBatchSize, TFloat lr, TFloat beta1, TFloat beta2, TFloat eps) {
    const TSize numThreads = gradsW.size();
    const TSize wCount = inpSize * outSize;

    // 1. Zsumuj gradienty ze wszystkich wątków do bufora wątku 0
    TFloat *const totalGradW = gradsW[0];
    TFloat *const totalGradB = gradsB[0];

    for (TSize t = 1; t < numThreads; ++t) {
        CFloat *const gW = gradsW[t];
#pragma omp simd
        for (TSize i = 0; i < wCount; ++i) {
            totalGradW[i] += gW[i];
        }

        CFloat *const gB = gradsB[t];
#pragma omp simd
        for (TSize i = 0; i < outSize; ++i) {
            totalGradB[i] += gB[i];
        }
    }


    static TSize adamStep = 0;

    // 2. Aktualizacja wag i biasów algorytmem Adam
    adamStep++;
    const TFloat invBatch = 1.0f / static_cast<TFloat>(totalBatchSize);
    const TFloat corr1 = 1.0f - std::pow(beta1, static_cast<TFloat>(adamStep));
    const TFloat corr2 = 1.0f - std::pow(beta2, static_cast<TFloat>(adamStep));

#pragma omp simd
    for (TSize i = 0; i < wCount; ++i) {
        const TFloat g = totalGradW[i] * invBatch;
        mW[i] = beta1 * mW[i] + (1.0f - beta1) * g;
        vW[i] = beta2 * vW[i] + (1.0f - beta2) * g * g;

        const TFloat mHat = mW[i] / corr1;
        const TFloat vHat = vW[i] / corr2;
        weights[i] -= lr * mHat / (std::sqrt(vHat) + eps);
    }

#pragma omp simd
    for (TSize i = 0; i < outSize; ++i) {
        const TFloat g = totalGradB[i] * invBatch;
        mB[i] = beta1 * mB[i] + (1.0f - beta1) * g;
        vB[i] = beta2 * vB[i] + (1.0f - beta2) * g * g;

        const TFloat mHat = mB[i] / corr1;
        const TFloat vHat = vB[i] / corr2;
        bias[i] -= lr * mHat / (std::sqrt(vHat) + eps);
    }

    // 3. Wyzeruj gradienty przed kolejnym krokiem
    zeroGrads();
}
*/

/*
void DenseLayer::runGradientCheck() {
    constexpr TSize B = 2;
    constexpr TSize IN = 4;
    constexpr TSize HID = 5;
    constexpr TSize OUT = 3;
    constexpr TSize THREAD = 0;

    DenseLayer l1(IN, HID, B, 1, DenseLayer::ACT::LRELU, 0);
    DenseLayer l2(HID, OUT, B, 1, DenseLayer::ACT::LIN, 1);

    std::mt19937 rng(42);
    std::uniform_real_distribution<TFloat> dist(-1.0f, 1.0f);

    // Losowa inicjalizacja wag, biasów, wejścia i celu (target)
    auto fillRand = [&](TFloat* ptr, TSize n) {
        for (TSize i = 0; i < n; ++i) ptr[i] = dist(rng);
    };

    fillRand(l1.weights, IN * HID);
    fillRand(l1.bias, HID);
    fillRand(l2.weights, HID * OUT);
    fillRand(l2.bias, OUT);

    std::vector<TFloat> X(B * IN);
    std::vector<TFloat> target(B * OUT);
    std::vector<TFloat> dY(B * OUT);
    fillRand(X.data(), X.size());
    fillRand(target.data(), target.size());

    // Funkcja straty: L = 0.5 * sum((Y - target)^2)
    auto computeLoss = [&]() -> double {
        CFloat* h = l1.forward(X.data(), B, THREAD);
        CFloat* y = l2.forward(h, B, THREAD);
        double loss = 0.0;
        for (TSize i = 0; i < B * OUT; ++i) {
            double diff = static_cast<double>(y[i]) - static_cast<double>(target[i]);
            loss += 0.5 * diff * diff;
        }
        return loss;
    };

    // 1. Gradient analityczny (forward + backward)
    l1.zeroGrads();
    l2.zeroGrads();

    CFloat* h = l1.forward(X.data(), B, THREAD);
    CFloat* y = l2.forward(h, B, THREAD);

    for (TSize i = 0; i < B * OUT; ++i) {
        dY[i] = y[i] - target[i]; // pochodna z 0.5 * (y - target)^2
    }

    CFloat* dH = l2.backward(dY.data(), B, THREAD);
    l1.backward(dH, B, THREAD);

    // 2. Porównanie z gradientem numerycznym (różnica centralna)
    constexpr TFloat eps = 1e-3f; // optymalny krok dla float32
    double maxRelErr = 0.0;

    auto checkArray = [&](const char* name, TFloat* params, CFloat* analGrads, TSize count) {
        for (TSize i = 0; i < count; ++i) {
            const TFloat orig = params[i];

            params[i] = orig + eps;
            const double lossPlus = computeLoss();

            params[i] = orig - eps;
            const double lossMinus = computeLoss();

            params[i] = orig; // przywrócenie wartości

            const double numGrad = (lossPlus - lossMinus) / (2.0 * eps);
            const double analGrad = static_cast<double>(analGrads[i]);

            const double denom = std::max({1e-6, std::abs(numGrad), std::abs(analGrad)});
            const double relErr = std::abs(numGrad - analGrad) / denom;
            maxRelErr = std::max(maxRelErr, relErr);

            if (relErr > 1e-2) {
                std::printf("BLAD [%s][%zu]: anal=%f, num=%f, relErr=%e\n",
                            name, i, analGrad, numGrad, relErr);
            }
        }
    };

    checkArray("l1.weights", l1.weights, l1.gradsW[THREAD], IN * HID);
    checkArray("l1.bias",    l1.bias,    l1.gradsB[THREAD], HID);
    checkArray("l2.weights", l2.weights, l2.gradsW[THREAD], HID * OUT);
    checkArray("l2.bias",    l2.bias,    l2.gradsB[THREAD], OUT);

    std::printf("Gradient Check zakonczony. Max blad wzgledny: %e\n", maxRelErr);
}
*/






}
