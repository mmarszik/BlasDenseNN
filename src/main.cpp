#include <iostream>
#include <vector>

#include "core/aalloc.h"
#include "core/network.h"
#include "args/args.h"

#include "data/data.h"

//#include "sand_box.h"

using namespace BDNN;

int main(const int argc, const char *argv[]) {
    const Args args = Args::parse(argc,argv);

    //BDNN::DenseLayer::runGradientCheck();

    Network net( {2,2,1} , 128 , 64 , ACT_F::LRELU  );

    net.uniformRnd( 2 , -0.1 , +0.1 , false );
    net.print();

    std::vector<TFloat> inpOut = {4, 2, 5};
    CFloat out = net.forwardOne( &inpOut[0] );
    std::cerr << out << std::endl;

    net.gradientOne( &inpOut[0] );
    net.printGradient();


    return 0;
}

