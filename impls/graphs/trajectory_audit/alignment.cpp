// Bounded exact discrete Frechet alignment with the registered planar grid check.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>

static bool open(int i,int j,const int* map,int rows,int cols) {
    return i>=0 && j>=0 && i<rows && j<cols && map[i*cols+j]==0;
}
static bool clear(const double* p,const double* q,const int* map,int rows,int cols,double unit,double ox,double oy) {
    auto cell=[&](double x,double y) { return std::pair<int,int>(std::floor((y+oy+unit/2)/unit),std::floor((x+ox+unit/2)/unit)); };
    auto a=cell(p[0],p[1]), b=cell(q[0],q[1]);
    if(!open(a.first,a.second,map,rows,cols)||!open(b.first,b.second,map,rows,cols)) return false;
    std::vector<double> cuts{0.,1.};
    for(int d=0;d<2;d++) {
        double delta=q[d]-p[d],off=d?oy:ox;
        if(std::abs(delta)<1e-14)continue;
        int lo=std::floor((std::min(p[d],q[d])+off+unit/2)/unit);
        int hi=std::ceil((std::max(p[d],q[d])+off+unit/2)/unit);
        for(int k=lo;k<=hi;k++) {
            double t=(k*unit-off-unit/2-p[d])/delta;
            if(t>0 && t<1)cuts.push_back(t);
        }
    }
    std::sort(cuts.begin(),cuts.end());
    auto prev=a;bool have=false;
    for(unsigned k=1;k<cuts.size();k++) {
        if(cuts[k]-cuts[k-1]<=1e-14)continue;
        double t=(cuts[k]+cuts[k-1])/2;
        auto c=cell(p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1]));
        if(!open(c.first,c.second,map,rows,cols))return false;
        if(have && std::abs(c.first-prev.first)+std::abs(c.second-prev.second)>1)return false;
        prev=c;have=true;
    }
    return true;
}
extern "C" double trajectory_frechet(const double* a,int n,const double* b,int m,const int* map,
                                     int rows,int cols,double unit,double ox,double oy,double bound) {
    const double inf=std::numeric_limits<double>::infinity();
    std::vector<double> previous(m,inf),current(m,inf);
    for(int i=0;i<n;i++) {
        std::fill(current.begin(),current.end(),inf);bool reachable=false;
        for(int j=0;j<m;j++) {
            double predecessor=(i==0&&j==0)?0.:std::min(previous[j],j?std::min(previous[j-1],current[j-1]):inf);
            if(!std::isfinite(predecessor))continue;
            double distance=std::hypot(a[2*i]-b[2*j],a[2*i+1]-b[2*j+1]);
            if(distance>bound || !clear(a+2*i,b+2*j,map,rows,cols,unit,ox,oy))continue;
            current[j]=std::max(distance,predecessor);reachable=true;
        }
        if(!reachable)return inf;
        previous.swap(current);
    }
    return previous[m-1];
}
