// Exact displacement range counts and episode unions, with containment bounds on a 2D tree.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
namespace {
constexpr double ks[] = {.5, 1., 2.};
struct Window { double x,y,r; int row,ep; };
struct Box {
    int lo,hi,left=-1,right=-1;
    double xmin,xmax,ymin,ymax,rmin,rmax;
    std::vector<uint64_t> mask;
};
struct Hit {
    int64_t count=0;
    int witness=-1, distant=-1;
    std::vector<uint64_t> bits;
};
class Search {
    const float* pos;
    int dims,h,words;
    bool point;
    std::vector<Window> windows;
    std::vector<Box> boxes;
    Window window(int i,int ep) const {
        double x=double(pos[(int64_t)(i+h)*dims])-pos[(int64_t)i*dims];
        double y=double(pos[(int64_t)(i+h)*dims+1])-pos[(int64_t)i*dims+1];
        return {x,y,std::sqrt(x*x+y*y),i,ep};
    }
    int build(int lo,int hi) {
        const Window &first=windows[lo];
        Box box{lo,hi,-1,-1,first.x,first.x,first.y,first.y,first.r,first.r,{}};
        for(int i=lo+1;i<hi;i++){
            const auto &v=windows[i]; box.xmin=std::min(box.xmin,v.x);box.xmax=std::max(box.xmax,v.x);
            box.ymin=std::min(box.ymin,v.y);box.ymax=std::max(box.ymax,v.y);
            box.rmin=std::min(box.rmin,v.r);box.rmax=std::max(box.rmax,v.r);
        }
        int id=(int)boxes.size(); boxes.emplace_back(std::move(box));
        if(hi-lo>128 && (boxes[id].xmin!=boxes[id].xmax || boxes[id].ymin!=boxes[id].ymax)){
            bool split_x=boxes[id].xmax-boxes[id].xmin>=boxes[id].ymax-boxes[id].ymin;
            int mid=lo+(hi-lo)/2;
            std::nth_element(windows.begin()+lo,windows.begin()+mid,windows.begin()+hi,
                [split_x](const Window&a,const Window&b){return split_x?a.x<b.x:a.y<b.y;});
            int left=build(lo,mid),right=build(mid,hi);
            boxes[id].left=left;boxes[id].right=right;
        }
        if(hi-lo>=words){
            auto &bits=boxes[id].mask;bits.resize(words);
            int left=boxes[id].left,right=boxes[id].right;
            if(left>=0 && !boxes[left].mask.empty() && !boxes[right].mask.empty())
                for(int j=0;j<words;j++)bits[j]=boxes[left].mask[j]|boxes[right].mask[j];
            else for(int i=lo;i<hi;i++)bits[windows[i].ep/64]|=uint64_t(1)<<(windows[i].ep%64);
        }
        return id;
    }
    bool far(int a,int b) const {
        double x=double(pos[(int64_t)a*dims])-pos[(int64_t)b*dims],
               y=double(pos[(int64_t)a*dims+1])-pos[(int64_t)b*dims+1];
        return x*x+y*y>=16.;
    }
    static double tolerance(double r1,double r2) {return std::min(.20,.02+.10*std::min(r1,r2));}
    static int first_level(const Window&a,const Window&b) {
        double x=a.x-b.x,y=a.y-b.y;
        double d=std::sqrt(x*x+y*y),eps=tolerance(a.r,b.r);
        return d<=.5*eps?0:d<=eps?1:d<=2*eps?2:3;
    }
    void witnesses(const Window&q,const Window&v,Hit&hit) const {
        if(!point || q.ep==v.ep)return;
        if(hit.witness<0)hit.witness=v.row;
        if(hit.distant<0 && far(q.row,v.row))hit.distant=v.row;
    }
    void visit(int id,const Window&q,int levels,Hit* hits) const {
        const Box &b=boxes[id];
        double lx=std::max({b.xmin-q.x,0.,q.x-b.xmax}),ly=std::max({b.ymin-q.y,0.,q.y-b.ymax});
        double ux=std::max(std::abs(b.xmin-q.x),std::abs(b.xmax-q.x)),
               uy=std::max(std::abs(b.ymin-q.y),std::abs(b.ymax-q.y));
        double lower=std::sqrt(lx*lx+ly*ly),upper=std::sqrt(ux*ux+uy*uy);
        int pending=levels;
        for(int k=0;k<3;k++) if(levels & (1<<k)){
            // Nearly equal bounds always fall through to float64 tests on original values.
            if(lower>ks[k]*tolerance(q.r,b.rmax)+1e-14){pending^=1<<k;continue;}
            if(upper<ks[k]*tolerance(q.r,b.rmin)-1e-14){
                pending^=1<<k;
                auto &hit=hits[k]; hit.count+=b.hi-b.lo;
                if(!b.mask.empty()) for(int j=0;j<words;j++)hit.bits[j]|=b.mask[j];
                else for(int i=b.lo;i<b.hi;i++)hit.bits[windows[i].ep/64]|=uint64_t(1)<<(windows[i].ep%64);
                if(point && hit.distant<0)
                    for(int i=b.lo;i<b.hi && hit.distant<0;i++)witnesses(q,windows[i],hit);
            }
        }
        if(!pending)return;
        if(b.left>=0){visit(b.left,q,pending,hits);visit(b.right,q,pending,hits);return;}
        for(int i=b.lo;i<b.hi;i++){
            const auto &v=windows[i];int first=first_level(q,v);
            for(int k=first;k<3;k++) if(pending&(1<<k)){
                auto &hit=hits[k];hit.count++;
                hit.bits[v.ep/64]|=uint64_t(1)<<(v.ep%64);witnesses(q,v,hit);
            }
        }
    }
public:
    Search(const float*p,int d,const int64_t*s,const int64_t*e,int episodes,int steps,bool ispoint)
        :pos(p),dims(d),h(steps),words((episodes+63)/64),point(ispoint){
        int64_t total=0;
        for(int ep=0;ep<episodes;ep++)total+=std::max(int64_t(0),e[ep]-s[ep]-h+1);
        windows.reserve(total);
        for(int ep=0;ep<episodes;ep++)for(int i=s[ep];i<=e[ep]-h;i++)windows.push_back(window(i,ep));
        if(!windows.empty())build(0,(int)windows.size());
    }
    void query(int j,int ep,int s,int e,int64_t* counts,int64_t* witnesses_out,int64_t* remote){
        Window q=window(j,ep);Hit hits[3];for(auto &hit:hits)hit.bits.resize(words);
        visit(0,q,7,hits);
        int total[3]{},nonoverlap[3]{},own_w[3]{-1,-1,-1},non_w[3]{-1,-1,-1};
        for(int i=s;i<=e-h;i++){
            int first=first_level(q,window(i,ep));
            for(int k=first;k<3;k++){
                total[k]++;
                if(i!=j)own_w[k]=i;
                if(std::abs(j-i)>=h){nonoverlap[k]++;non_w[k]=i;}
            }
        }
        for(int k=0;k<3;k++) {
            auto &hit=hits[k];int donors=-1;
            for(auto v:hit.bits)donors+=__builtin_popcountll(v);
            counts[k*6]=hit.count-total[k];counts[k*6+1]=donors;
            counts[k*6+2]=nonoverlap[k];counts[k*6+3]=total[k]-1;
            counts[k*6+4]=nonoverlap[k]>0;counts[k*6+5]=total[k]>1;
            witnesses_out[k*3]=hit.witness;
            witnesses_out[k*3+1]=non_w[k]>=0?non_w[k]:hit.witness;
            witnesses_out[k*3+2]=own_w[k]>=0?own_w[k]:hit.witness;
            remote[k]=hit.distant;
        }
    }
};
}
extern "C" int displacements(const float*p,int d,const int64_t*s,const int64_t*e,int ep,int h,
        const int64_t*q,int nq,int point,int64_t*out,int64_t*witness,int64_t*remote){
    try{
        Search tree(p,d,s,e,ep,h,point!=0);
        for(int i=0;i<nq;i++){
            int a=std::upper_bound(s,s+ep,q[i])-s-1;
            tree.query(q[i],a,s[a],e[a],out+i*18,witness+i*9,remote+i*3);
        }
        return 0;
    }catch(...){return 1;}
}
