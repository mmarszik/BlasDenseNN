#include "aalloc.h"

namespace BDNN {

void afree(void * const v) {
    std::free( v );
}

TFloat* aalloc(CSize size) {
    return static_cast<TFloat*>(std::aligned_alloc(MEM_ALIGNMENT, sizeof(TFloat)*size));
}


}
