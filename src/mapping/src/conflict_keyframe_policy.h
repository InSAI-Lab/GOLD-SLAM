// GOLD-SLAM integration (2026-10-24); original/derived portions retain their terms.

#pragma once
// Conflict selection depends only on previously observed training residuals.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ckf {
struct Evidence {
    double ema = 0., far = 0., near = 0.;
    int hits = 0, observations = 0, last_round = -1;
};
struct Policy {
    std::vector<Evidence> evidence;
    std::mt19937 generator;
    double threshold = .10;
    int persistence = 2, max_extra = 14;
    explicit Policy(unsigned seed = 1) : generator(seed ^ 0x434b46u) {}

    void observe(int index, int round, double far, double near, int supported) {
        if (index < 0 || round < 0 || !std::isfinite(far+near))
            throw std::invalid_argument("Invalid CKF observation");
        evidence.resize(std::max(evidence.size(), size_t(index+1)));
        auto& e = evidence[index];
        // Multiple optimizations in one round cannot establish persistence.
        if (e.last_round == round) return;
        e.last_round = round;
        e.far = far; e.near = near;
        const double fraction = supported >= 32 ? far+near : 0.;
        e.ema = e.observations ? .8*e.ema + .2*fraction : fraction;
        e.hits = fraction >= threshold ? e.hits+1 : 0;
        ++e.observations;
    }

    double score(int index, int round) const {
        if (index >= int(evidence.size())) return 0.;
        const auto& e = evidence[index];
        if (e.hits < persistence || e.ema < threshold || e.last_round >= round) return 0.;
        return e.ema * std::exp(-std::max(0,round-e.last_round-1)/50.);
    }

    std::vector<int> sample(const std::vector<int>& candidates, int count, int round, bool weighted) {
        std::vector<std::pair<double,int>> keys;
        std::uniform_real_distribution<double> uniform(0.,1.);
        for (int index : candidates) {
            double weight = weighted ? 1. + 3.*std::min(1.,score(index,round)/.3) : 1.;
            double u = std::max(uniform(generator),1e-12);
            keys.emplace_back(-std::log(u)/weight,index);
        }
        count = std::min(count,int(keys.size()));
        std::partial_sort(keys.begin(),keys.begin()+count,keys.end());
        std::vector<int> selected;
        for (int i=0;i<count;++i) selected.push_back(keys[i].second);
        return selected;
    }

    std::vector<int> select(const std::vector<int>& original, int train_count,
                            int recent_count, int round, const std::string& mode) {
        if (mode=="off" || mode=="uniform70") return original;
        if (mode!="ckf70" && mode!="ckf84" && mode!="uniform84")
            throw std::invalid_argument("Unknown CKF mode");
        std::vector<int> result=original, eligible;
        for(int i=0;i<train_count;++i) if(score(i,round)>0) eligible.push_back(i);
        if(mode=="ckf84" || mode=="uniform84") {
            const int count=std::min(max_extra,int(original.size()/5));
            if(mode=="uniform84") {
                eligible.resize(train_count);std::iota(eligible.begin(),eligible.end(),0);
            }
            // Each eligible view gets at most one additional step in this round.
            auto extra=sample(eligible,count,round,mode=="ckf84");
            result.insert(result.end(),extra.begin(),extra.end());
        }
        return result;
    }
};
}
