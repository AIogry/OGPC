// Exact endpoint filtering inside a lossless kd-tree range search.
// Inputs are in kd order. Recorded physical values remain float32, differences,
// quaternion normalization, and each protocol boundary comparison use float64.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
const double pi = std::acos(-1.0);
const double angle = pi/12.0;

inline double norm2(const float* a, const float* b, int n) {
    double sum = 0;
    for (int i=0; i<n; ++i) {
        double d = double(a[i])-b[i];
        sum += d*d;
    }
    return sum;
}

struct Entry {
    const float* q;
    const float* v;
    const float* donor;
    const int32_t* order;
    const int32_t* remaining;
    const int32_t* nodes;
    const double* splits;
    const double* bounds;
    const double* features;
    int nq, nv, nf, h, size=0;
    int32_t* ids;
    uint8_t* level;
    double quaternion[4];

    void visit(int node) {
        const double* box = bounds + size_t(node)*2*nf;
        for (int k=0; k<nf; ++k) {
            // Outward slack applies solely to pruning projected features.
            if (features[k] < box[k] - 1.00000001 || features[k] > box[nf+k] + 1.00000001) return;
        }
        const int32_t* n=nodes+size_t(node)*5;
        int lo=n[0], hi=n[1], dim=n[2];
        if (dim >= 0) {
            if (features[dim] <= splits[node]+1.00000001) visit(n[3]);
            if (features[dim] >= splits[node]-1.00000001) visit(n[4]);
            return;
        }
        for (int i=lo; i<hi; ++i) {
            if (remaining[i] < h) continue;
            const float* p = donor + size_t(i)*(nq+nv);
            const float* w = p+nq;
            double vl = norm2(v,w,3);
            if (vl > .8*.8) continue;
            double va = norm2(v+3,w+3,3);
            if (va > 4.) continue;
            double dz=std::abs(double(q[2])-p[2]);
            if (dz > .1) continue;
            double qnorm=0., dot=0.;
            for (int j=0;j<4;++j) qnorm+=double(p[3+j])*p[3+j];
            qnorm=std::sqrt(qnorm);
            for (int j=0;j<4;++j) dot+=quaternion[j]*(double(p[3+j])/qnorm);
            double rotation=2.*std::acos(std::min(1.,std::abs(dot)));
            if (rotation > 2.*angle) continue;
            double jmax=0., jsum=0., wmax=0., wsum=0.;
            const int joints=nq-7;
            for (int j=0;j<joints;++j) {
                double d=double(q[7+j])-p[7+j];
                jmax=std::max(jmax,std::abs(d)); jsum+=d*d;
                d=double(v[6+j])-w[6+j];
                wmax=std::max(wmax,std::abs(d)); wsum+=d*d;
            }
            double distance = std::max({std::sqrt(vl)/.4,std::sqrt(va),dz/.05,rotation/angle,
                                        std::sqrt(jsum/joints)/.2,jmax/.5,std::sqrt(wsum/joints)/1.5,wmax/4.});
            if (distance <= 2.) {
                ids[size]=order[i];
                level[size++]=(distance<=.5 ? 0 : (distance<=1. ? 1 : 2));
            }
        }
    }
};
}

extern "C" int entry_query(const float* pos, const float* vel, const float* donor, const int32_t* order,
    const int32_t* remaining, const int32_t* nodes, const double* splits, const double* bounds,
    const double* features, int nq, int nv, int nf, int h, int32_t* ids, uint8_t* level) {
    Entry search{pos,vel,donor,order,remaining,nodes,splits,bounds,features,nq,nv,nf,h,0,ids,level,{}};
    double len=0.;
    for(int j=0;j<4;++j) len+=double(pos[3+j])*pos[3+j];
    for(int j=0;j<4;++j) search.quaternion[j]=double(pos[3+j])/std::sqrt(len);
    search.visit(0);
    return search.size;
}
