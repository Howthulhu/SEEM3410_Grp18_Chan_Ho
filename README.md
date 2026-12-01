{\rtf1\ansi\ansicpg950\cocoartf2908
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fnil\fcharset0 HelveticaNeue;}
{\colortbl;\red255\green255\blue255;\red17\green17\blue18;\red255\green255\blue255;}
{\*\expandedcolortbl;;\cssrgb\c8235\c8235\c9020;\cssrgb\c100000\c100000\c100000;}
\paperw11900\paperh16840\margl1440\margr1440\vieww29200\viewh15940\viewkind0
\deftab720
\pard\pardeftab720\partightenfactor0

\f0\fs28 \cf2 \cb3 \expnd0\expndtw0\kerning0
# README\
\
## Project Overview\
\
This project simulates a supermarket checkout area with staffed counters and self-checkout kiosks, using real POS data from a Polish supermarket chain (2017\'962019). It answers: how many staffed counters and self-checkout kiosks should the store operate to minimise average customer waiting time, subject to a fixed daily operating budget?\
\
## Software Requirements\
\
- Python 3.8+\
- SimPy 4.x\
- NumPy 1.21+\
- Pandas 1.3+\
\
Install with:\
\
pip install simpy numpy pandas\
\
## Run Instructions\
\
### Step 1: Clean the data\
\
python 01_clean_data.py\
\
Loads the POS transaction and operator log CSV files, builds the 15-minute arrival profile, basket-size distribution, service-time regressions, and residuals, and saves them to outputs/.\
\
### Step 2: Run the simulation\
\
python 02_simulation.py\
\
Runs 30 replications for each capacity scenario using common random numbers, computes waiting time, 90th-percentile wait, proportion waiting over 2 minutes, queue lengths, utilisation, and daily cost, and saves results to outputs/.\
\
## Seeds and Configuration\
\
- Random seeds: 0\'9629 (30 replications)\
- Capacity scenarios: 7+5 (baseline), 6+5, 5+10, 4+15, 3+17, 8+0\
- Daily budget: 6022.4 PLN (baseline cost)\
- Warm-up: 60 minutes; measurement window: 07:00\'9622:00\
- Customer-choice parameters (TAU, PREF_MEAN, PREF_SD) and cost parameters are set in 02_simulation.py\
\
## Input Data\
\
Six CSV files in the project root:\
\
- POS_transactions_20171207-20171219.csv\
- POS_transactions_20190213-20190226.csv\
- POS_transactions_20190328-20190410.csv\
- POS_operator_logs_20171207-20171219.csv\
- POS_operator_logs_20190213-20190226.csv\
- POS_operator_logs_20190328-20190410.csv\
\
## Output Files\
\
- outputs/replication_results.csv\
- outputs/scenario_summary.csv\
- outputs/paired_differences.csv\
- outputs/arrival_profile.csv\
- outputs/basket_distribution.csv\
- outputs/service_parameters.json\
- outputs/staffed_residuals.npy\
- outputs/self_checkout_residuals.npy\
\
## Reproducing the Main Results\
\
1. Ensure all six input CSV files are in the project root.\
2. Run python 01_clean_data.py.\
3. Run python 02_simulation.py.\
4. Check outputs/scenario_summary.csv and outputs/paired_differences.csv\
\
python 03_simulation_sensitvity&interesting.py is for sensitivity analysis and interesting findings, it is not required to run to reproduce the main results in report\
\
Because the seeds (0\'9629) are fixed and the customer streams are pre-drawn, the results are fully reproducible on the same machine and Python version.\
}
