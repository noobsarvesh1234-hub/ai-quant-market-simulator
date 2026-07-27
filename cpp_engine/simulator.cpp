#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

using namespace std;

int main() {
    double current_price, expected_return, volatility, time_in_years;
    int num_sims;
    
    if (!(cin >> current_price >> expected_return >> volatility >> time_in_years >> num_sims)) {
        return 1;
    }
    
    int trading_days = 100;
    double dt = time_in_years / trading_days;
    double drift = (expected_return - 0.5 * volatility * volatility) * dt;
    double vol_sqrt_dt = volatility * sqrt(dt); 
    
    vector<double> paths(num_sims, current_price);
    random_device rd;
    mt19937 gen(rd());
    normal_distribution<double> dist(0.0, 1.0);
    
    for (int day = 1; day <= trading_days; day++) {
        for (int i = 0; i < num_sims; i++) {
            paths[i] *= exp(drift + vol_sqrt_dt * dist(gen));
        }
        
        vector<double> sorted_paths = paths;
        sort(sorted_paths.begin(), sorted_paths.end());
        
        double lower_bound = sorted_paths[num_sims * 0.05];
        double mean_path = sorted_paths[num_sims * 0.50];
        double upper_bound = sorted_paths[num_sims * 0.95];
        
        cout << mean_path << "," << upper_bound << "," << lower_bound << "\n";
        cout.flush();
    }
    return 0;
}