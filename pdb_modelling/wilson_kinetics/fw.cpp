#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
// Same 120 trapezoid-free samples as error_model.french_wilson, combining the
// two exponential factors before normalising; the prior factor x stays outside.
extern "C" void integrate(long count, const double* obs, const double* sig, const double* prior,
                          const bool* centric, double* out, double* sd) {
    const int nodes = 120;
    double x[nodes], logp[nodes], w[nodes];
    for(long i=0;i<count;++i){
        double step = std::sqrt(std::max(0.,obs[i])+6*sig[i]+3*prior[i])/(nodes-1);
        double invvar = -0.5/(sig[i]*sig[i]);
        double wilson = (centric[i]?-0.5:-1.)/prior[i];
        double peak=-INFINITY;
        for (int j=0;j<nodes;j++){
            x[j]=step*j;
            double s=x[j]*x[j], diff=s-obs[i];
            logp[j]=diff*diff*invvar+s*wilson;
            peak=std::max(peak,logp[j]);
        }
        for(int j=0;j<nodes;j++)logp[j]-=peak;
        vvexp(w,logp,&nodes);
        double z=0., s1=0., s2=0.;
        for (int j=0;j<nodes;j++){
            double weight=centric[i]?w[j]:w[j]*std::max(x[j],1e-30);
            z+=weight; s1+=weight*x[j]; s2+=weight*x[j]*x[j];
        }
        out[i]=s1/z; sd[i]=std::sqrt(std::max(s2/z-out[i]*out[i],0.));
    }
}
