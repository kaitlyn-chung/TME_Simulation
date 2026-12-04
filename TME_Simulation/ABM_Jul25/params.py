# params.py
# All ABM parameters are defined here

import math

# Grid size
# assume x/y dimension of each grid is 50μm (~single cell dimension)
grid_width  = 100
grid_height = 100

# Time step (delta t) for PDE updates
delta_t = 1

# Time step (delta t) for diffusion updates
delta_t_diffusion = 60

# Time step for ABM update
timestep = 21600 # sec = 6h

# Diffusion coefficients (unit: grid²/sec)
D_Arg1 = 0.04    # = 100 μm²/sec
D_CCL2 = 0.02    # = 50 μm²/sec 
D_IFNg = 0.04    # = 100 μm²/sec 
D_IL2  = 0.04    # = 100 μm²/sec 
D_IL10 = 30/(50*50)    # = 30 estimated, 1.4 μm²/sec 
D_NO = 1.52    # = 3800 μm²/sec 
D_O2 = 1.12    # = 2800 μm²/sec 
D_TGFb  =  0.0104    # = 26 μm²/sec
D_VEGFA =  0.0116   # = 29 μm²/sec
D_IL12 = 0.026    # = 65 μm²/sec, estimation based on IL-2

# Decay rates (unit: 1/sec)
lambda_Arg1 = math.log(2)/(30*60)  # = 30 min half life, 1/sec
lambda_CCL2 = 0.838/3600  # = 0.838 k degradation rate, 1/sec
lambda_IFNg = math.log(2)/(1.1*60)  # = 1.1 min half life, 1/sec
# lambda_IL2 = 2.78e-5  # 1/sec
lambda_IL2 = math.log(2)/(6*60)  # = 6 min half life, 1/sec
lambda_IL10 = 4.6e-5  # 1/sec
lambda_NO = 1e-2 # 1/sec
lambda_O2 = 1e-5  # 1/sec
lambda_TGFb  = 1.65e-4  # 1/sec
lambda_VEGFA = 1.65e-4  # 1/sec
lambda_IL12 = 3e-5  # 1/sec, estimation

# Molecular weights (unit: g/mol)
MW_Arg1 = 4.1e+4 * 3 # g/mol = Da, homotrimer
MW_CCL2 = 1.4e+4 # g/mol = Da
MW_IFNg = 3.49e+4 # g/mol = Da, homodimer
MW_IL2 = 1.5e+4 # g/mol = Da
MW_IL10 = 1.8e+4 # g/mol = Da
MW_NO = 30 # g/mol = Da
MW_O2 = 32 # g/mol = Da
MW_TGFb = 4.4e+4 # g/mol = Da
MW_VEGFA = 4.4e+4 # g/mol = Da
MW_IL12 = 7e+4 # g/mol = Da, heterodimer

# Release rates by mass (unit: g/sec)
Arg1_release_mass = 6.64e-9 * 1e-2 # g/sec, by MDSC
CCL2_release_mass = 2.86e-20 # by cancer cells
IFNg_release_mass = 7.64e-19 # by cancer, M1, CD4T, CD8T
IL2_release_mass = 1.43e-19 # by CD8T
IL10_release_Treg_mass = 6.25e-23 # by Treg
IL10_release_M_mass = 6.25e-22 # by MDSC, M2 MF
NO_release_mass = 1.71e-16 # by MDSC
TGFb_release_Treg_mass = 6.1e-20 # by Treg
TGFb_release_M2_mass = 1.04e-20 # by M2
TGFb_release_cancer_mass = 1.06e-20 # by cancer
VEGFA_release_M2_mass = 1.97e-22 # by M2
VEGFA_release_cstem_mass = 1.27e-22 # by cancer stem cells
VEGFA_release_cancer_mass = 1.27e-21 # by other cancer cells
IL12_release_mass = 5e-19 # by M1

# Release rates by molecule (unit: molecules/sec)
Avogadro_No = 6.022e+23 # molecules per mole
Arg1_release = Arg1_release_mass * Avogadro_No / MW_Arg1
CCL2_release = CCL2_release_mass * Avogadro_No / MW_CCL2
IFNg_release = IFNg_release_mass * Avogadro_No / MW_IFNg
IL2_release  = IL2_release_mass * Avogadro_No / MW_IL2
IL10_release_Treg = IL10_release_Treg_mass * Avogadro_No / MW_IL10
IL10_release_M = IL10_release_M_mass * Avogadro_No / MW_IL10
NO_release = NO_release_mass * Avogadro_No / MW_NO
TGFb_release_Treg = TGFb_release_Treg_mass * Avogadro_No / MW_TGFb
TGFb_release_M2 = TGFb_release_M2_mass * Avogadro_No / MW_TGFb
TGFb_release_cancer = TGFb_release_cancer_mass * Avogadro_No / MW_TGFb
VEGFA_release_M2 = VEGFA_release_M2_mass * Avogadro_No / MW_VEGFA
VEGFA_release_cstem = VEGFA_release_cstem_mass * Avogadro_No / MW_VEGFA
VEGFA_release_cancer = VEGFA_release_cancer_mass * Avogadro_No / MW_VEGFA
IL12_release = IL12_release_mass * Avogadro_No / MW_IL12

# Consumption rates (unit: molecules/sec)
O2_uptake = 1e-5 # oxygen consumption by cells
VEGFA_uptake = 5e-5 # VEGFA uptake by endothelial cells
IFNg_uptake_cancer = 0.001 # IFNg consumption by cancer cells
k_IL2_uptake = 1e-3 # IL2 consumption by T cells, 1/sec
k_IL12_uptake = 1e-3 # IL12 consumption
k_CCL2_uptake = 1e-5 # CCL2 consumption
k_Arg1_uptake = 1e-3 # Arg1 consumption by T cells

# Cancer Cell parameters
CancerCell_stemGrowthRate = (69/365)/(24*3600) # = 0.18/day: originally 2.9e-6 /sec = 0.25/day, stem cell growth rate
CancerCell_asymDivProb = 0.95 # probability of cancer stem cell asymmetric division
CancerCell_progGrowthRate = 5.8e-6 # /sec = 0.5/day, progenitor growth rate
CancerCell_progDivMax = 6 # max divisions of progenitor
CancerCell_senescentDeathRate = 1.2e-5 # /sec = 1/day, senescent death rate
CancerCell_stemMoveProb = 0.8 # probability of stem migration per timestep
CancerCell_MoveProb = 1 # probability of non-stem migration per timestep

# CD8T Cell parameters
cd8_commitment_delay = 5*24*3600 # sec = 5 days delay from activation to memory commitment, clonal expansion
p_memory_diff = 0.05 # probability of differentiating into memory T cell after commitment delay
p_death_diff = 0.5 # probability of dying after commitment delay (either dying, memory_diff, or remaining activated are the options here)
TCD8_lifespanMean = 80*24*3600 # sec = 1.29 days
TCD8_lifespanSD = 32.397*24*3600 # sec = 0.15 days
TCD8_moveProb = 1 # migration probability at each timestep
TCD8_prolif_IL2th_mass = 6.346e-2 # sec * g/L = 63460 sec * ng/mL
TCD8_prolif_IL2th = TCD8_prolif_IL2th_mass * 1.25e-10 * Avogadro_No / MW_IL2 # sec * molecules / grid
TCD8_div_Interval = 43200 # sec = 12h
TCD8_div_limit_effector = 8 # higher division limit for clonal expansion
TCD8_div_limit_memory = 4
k_TCD8_killing = 1.16e-5 # cell/sec = 1 cell/day
MDSC_supp_max = 0.8 # maximum suppression of TCD8 killing by MDSC
k_cytokine_CD8 = 1e-5 # 1/sec, rate of becoming fully active once TCR signal is above threshold
TCD8_kill_cooldown = 2*3600 # sec, two hours to cooldown

# Coefficients in Hill function of TCD8 inhibition
k_hill_MDSC_TCD8 = 2 # Half‐maximal inhibition = 2 MDSCs in neighborhood
n_hill_MDSC_TCD8 = 1 # no cooperative inhibition
# IC50_Arg1_TCD8 = 5.3e+11 # molecules = 61.7 mU
# IC50_NO_TCD8 = 7.5e-10 * 1.25e-10 * Avogadro_No # molecules = 7.5e-10 M

# CD4T Cell parameters
# init_naive_frac = 0.05 # check this value
cd4_commitment_delay = 3*24*3600 # sec = 3 days
EC50_TGFb_Treg = 5-12 * 1.25e-10 * Avogadro_No # molecules = 5pM appoximation
EC50_IL2_Treg = 4e-12 * 1.25e-10 * Avogadro_No  # molecules = 4pM
EC50_IL2_Helper = 50e-12 * 1.25e-10 * Avogadro_No # molecules = 50pM approximation based on memory CD4 EC50
k_TCR_activation = 1e-4 # 1/(molecules/grid * sec) activation within a few hours
k_cytokine_CD4 = 1e-5 # 1/sec, rate of becoming fully active once TCR signal is above threshold
TCD4_lifespanMean = 47*24*3600 # sec = 1.29 days
TCD4_lifespanSD = 24.29*24*3600 # sec = 0.15 days
TCD4_Treg_frac = 0.2 # 20% of CD4 is Treg by default
TCD4_moveProb = 1 # migration probability at each timestep
TCD4_k_Th_diff_Treg = 2.55e-7 # /sec = 0.022 /day Th -> Treg differentiation rate
k_TCD4_div = 1.16e-5 # /sec = 1/day
TCD4_div_Interval = 43200 # sec = 12h
CD4_DIVISION_LIMIT = 4 # Add missing parameter
p_contraction = 0.2
TCD4_death_rate = 1/(10*24*3600) # Mean survival post-contraction of 10 days
EC50_Arg1_Treg = 1.9e+11 # molecules = 22.1 mU Arg1
k_Arg1_Treg_div = 2.43e-05 # /sec = 2.1 times /day

# MDSC parameters
MDSC_lifespanMean = 67*24*3600 # sec = 67 days
MDSC_lifespanSD = 1*24*3600 # sec = 1 day
MDSC_moveProb = 0.1 # migration probability at each timestep

# Macrophage parameters
#Mac_lifespanMean = 4.32e+6 # sec = 50 days
Mac_lifespanMean = 4.32e+6 # sec = 50 days
Mac_lifespanSD = 8.64e+4 # sec = 1 day
Mac_moveProb = 0.5 # migration probability at each timestep
k_Mac_M1_pol = 3.215e-7 # /sec = 0.02/day, M2 to M1 polarization rate
k_Mac_M2_pol = 2.894e-6 # /sec = 0.25/day, M1 to M2 polarization rate
EC50_TGFb_M2 = 1.4e-10 * 1.25e-10 * Avogadro_No # molecules = 1.4e-10 M induction of M2 pol
EC50_IL10_M2 = 8e-12 * 1.25e-10 * Avogadro_No # molecules = 8e-12 M induction of M2 pol
EC50_IFNg_M1 = 2.9e-9 * 1.25e-10 * Avogadro_No # molecules = 2.9e-9 M induction of M1 pol
EC50_IL12_M1 = 1.4e-10 * 1.25e-10 * Avogadro_No # molecules = 1.4e-10 M induction of M1 pol
IC50_IL10_phago = 2.7e-10 * 1.25e-10 * Avogadro_No # molecules = 2.7e-10 M inhibition of M1 phagocytosis
n_hill_IL10_phago = 2 # hill-coefficient of inhibition
k_M1_phago = 5.787e-6 # /sec = 0.5/day

# Immune Cell Recruitment parameters
k_TCD8_rec = 2.5e-7 # molecules/sec, estimate
k_TCD4_rec = 1.25e-7 # molecules/sec, estimate
k_MDSC_rec_base = 2.43e-8 # molecules/sec = 0.0021/day
#k_MDSC_rec_max = 1.4e-5 # molecules/sec = 1.2/day max recruitment rate at saturated CCL2
k_MDSC_rec_max = 1.4e-7 # molecules/sec = 0.012/day max recruitment rate at saturated CCL2
EC50_CCL2_MDSC_rec = 5e-10 * 1.25e-10 * Avogadro_No # molecules = 5e-10 M
k_Mac_rec = 2.46e-7 # molecules/sec = 1.7e5 cell/mL/day
M1_M2_rec_ratio = 1.3 # 1.3:1 M1:M2 recruitment ratio (model.py converts to P(M1) = r/(1+r))

# --- PD-L1 (Tumor cells) ---
PDL1_baseline_mean      = 0.15        # normalized surface expression [0–1]
PDL1_baseline_sd        = 0.05        # cell-to-cell heterogeneity
PDL1_IFNg_max           = 0.75        # max fold-upregulation above baseline
EC50_IFNg_PDL1          = 1.43e-9 * Avogadro_No * 1.25e-10 # M, 50ng/mL
k_PDL1_upregulation     = 1e-5        # 1/sec, rate toward IFNg-driven target
k_PDL1_decay            = 5e-6        # 1/sec, surface turnover (~half-life ~38h)

# --- PD-1 (CD8 T cells) ---
PD1_baseline            = 0.05        # resting/naive PD-1 level [0–1]
k_PD1_upregulation      = 1e-5       # 1/(molecules/grid * sec) — scales with IL-2 field
k_PD1_decay             = 1e-6        # 1/sec, decay when unstimulated

# --- PD-1:PD-L1 interaction & exhaustion ---
k_PD1_signaling         = 2e-5        # 1/sec per tumor contact, exhaustion signal accumulation (x (w_TCR_exhaustion + PD-1·PD-L1))
k_exhaustion_rate       = 1e-5        # 1/sec, exhaustion_level tracks signal
k_exhaustion_recovery   = 5e-7        # 1/sec, partial recovery rate
w_TCR_exhaustion        = 1.0         # weight of antigen (TCR) contact in exhaustion signal, relative to PD-1·PD-L1
terminal_kill_factor    = 0.25        # killing multiplier for terminally exhausted CD8
k_terminal_commit       = 1/(5*24*3600)  # 1/sec, rate of terminal commitment once level > exhaustion_threshold_term (mean 5 d as progenitor-exhausted; placeholder)

exhaustion_threshold_eff = 0.3
exhaustion_threshold_term = 0.70

how_exhausted = 0.8

# --- Established-tumor initial conditions (0 = all initial T cells naive, original behaviour) ---
f_CD8_init_exhausted = 0.0   # fraction of initial CD8s seeded activated + exhausted (level in [threshold_eff, 1])
f_CD4_init_diff      = 0.0   # fraction of initial CD4s seeded differentiated (Treg w.p. TCD4_Treg_frac, else helper)
f_CD8_rec_primed     = 0.0   # fraction of recruited CD8s that arrive exhaustion-primed (PD-1 high, level in [0, threshold_eff))