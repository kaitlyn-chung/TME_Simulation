# agents.py
# All cellular agents are defined here

from mesa import Agent
from enum import Enum, auto
import random
import numpy as np
from . import params as P
import math


class CancerSubtype(Enum):
    STEM        = auto()
    PROGENITOR  = auto()
    SENESCENT   = auto()

class CancerCell(Agent):
    """
    - STEM cells divide at rate CancerCell_stemGrowthRate.  Each division is:
        • Asymmetric (prob = CancerCell_asymDivProb):  produces one STEM + one PROGENITOR.
        • Symmetric  (prob = 1 − CancerCell_asymDivProb): produces two STEM.
    - PROGENITOR cells divide at rate CancerCell_progGrowthRate, up to a maximum of Q divisions.
      After CancerCell_progDivMax divisions, a progenitor becomes SENESCENT.
    - SENESCENT cells do not divide; they die at rate CancerCell_senescentDeathRate.
    """
    def __init__(self, unique_id, model, subtype=CancerSubtype.STEM):
        super().__init__(unique_id, model)
        self.subtype = subtype
        self.alive = True

        # For PROGENITOR cells, track how many times they've divided so far
        # (once this hits P.Q, that agent switches to SENESCENT).
        self.divisions_done = 0

        # Optionally track "age" if needed; not strictly required here:
        self.age = 0

        # ALWAYS draw
        pdl1_draw = random.gauss(P.PDL1_baseline_mean, P.PDL1_baseline_sd)
        pdl1_draw = max(0.0, min(1.0, pdl1_draw))

        self.pdl1 = pdl1_draw


    def step(self):
        # Check if agent has a valid position
        if not hasattr(self, "pos") or self.pos is None:
            return
            
        x, y = self.pos
        # Secrete TGFb, CCL2
        self.model.TGFb_secretion_map[x, y] += P.TGFb_release_cancer * self.model.timestep
        self.model.CCL2_secretion_map[x, y] += P.CCL2_release * self.model.timestep

        # Uptake CCL2
        local_CCL2 = self.model.CCL2_field[x, y]
        self.model.CCL2_consumption_map[x, y] += (P.k_CCL2_uptake * local_CCL2 * self.model.timestep)
        
        # Consume IFNg
        local_IFNg = self.model.IFNg_field[x, y] # looks at local IFNg signal for upregulation of PDL1 and uptake
        self.model.IFNg_consumption_map[x, y] += P.IFNg_uptake_cancer * local_IFNg * self.model.timestep
        # Control of IFNg dynamics
        IFNg_signal = local_IFNg / (local_IFNg + P.EC50_IFNg_PDL1) # MM kinetics
        pdl1_target = P.PDL1_baseline_mean + P.PDL1_IFNg_max * IFNg_signal

        # If upregulated increase PDL1, if downregulated decrease PDL1
        k = (P.k_PDL1_upregulation 
            if pdl1_target > self.pdl1 
            else P.k_PDL1_decay)

        self.pdl1 += k * (pdl1_target - self.pdl1) * self.model.timestep
        self.pdl1 = max(0.0, min(1.0, self.pdl1))

        if self.subtype == CancerSubtype.STEM:
            self._stem_behavior(x, y)
            
            # Secrete VEGFA at VEGFA_release_cstem rate (molecules/sec)
            self.model.VEGFA_secretion_map[x, y] += P.VEGFA_release_cstem * self.model.timestep

        elif self.subtype == CancerSubtype.PROGENITOR:
            self._progenitor_behavior(x, y)
            
            # Secrete VEGFA at VEGFA_release_cancer rate (molecules/sec)
            self.model.VEGFA_secretion_map[x, y] += P.VEGFA_release_cancer * self.model.timestep

        elif self.subtype == CancerSubtype.SENESCENT:
            self._senescent_behavior(x, y)
            
            # Secrete VEGFA at VEGFA_release_cancer rate (molecules/sec)
            self.model.VEGFA_secretion_map[x, y] += P.VEGFA_release_cancer * self.model.timestep

        # Migration (only if still alive and has valid position)
        if self.alive and self.pos is not None:
            self._migrate()

    def advance(self):
        """For SimultaneousActivation compatibility"""
        pass

    def _stem_behavior(self, x, y):
        """
        Stem cell divides at rate Rs = P.CancerCell_stemGrowthRate (units: 1/sec).
        In a timestep‐sized time step, probability of any division = P.CancerCell_stemGrowthRate * timestep.
        If division occurs:
          - With prob = CancerCell_asymDivProb: one daughter = STEM, one = PROGENITOR.
          - Else (prob = 1 - CancerCell_asymDivProb): both daughters = STEM.
        """

        # 1) Attempt a division event this tick
        if random.random() < P.CancerCell_stemGrowthRate * self.model.timestep:
            # 2) Choose symmetric vs. asymmetric
            if random.random() < P.CancerCell_asymDivProb:
                # ASYMMETRIC → produce 1 STEM, 1 PROGENITOR
                # (We reuse this agent as one daughter and spawn a new agent for the other)
                # Decide randomly which subtype this agent "stays as" depending on daughter
                if random.random() < 0.5:
                    daughter_subtype = CancerSubtype.PROGENITOR
                    parent_subtype = CancerSubtype.STEM
                else:
                    daughter_subtype = CancerSubtype.STEM
                    parent_subtype = CancerSubtype.PROGENITOR

                sucessful_division = self._spawn_daughter(daughter_subtype, x, y)
                if sucessful_division:
                    self.subtype = parent_subtype

            else:
                # SYMMETRIC STEM → both daughters are STEM
                # We keep this agent as STEM, and spawn one additional STEM
                sucessful_division = self._spawn_daughter(CancerSubtype.STEM, x, y)
                # (the existing agent remains STEM)

    def _progenitor_behavior(self, x, y):
        """
        Progenitor cell divides at rate Rp = P.CancerCell_progGrowthRate (units: 1/sec), 
        up to P.CancerCell_progDivMax total divisions. 
        After it has divided P.CancerCell_progDivMax times,
        it switches to SENESCENT and stops dividing.
        """
        # 1) Check if it's already exhausted its allowed divisions
        if self.divisions_done >= P.CancerCell_progDivMax:
            # Convert to SENESCENT immediately
            self.subtype = CancerSubtype.SENESCENT
            return

        # 2) Attempt a division event this tick
        if random.random() < P.CancerCell_progGrowthRate * self.model.timestep:
            # Keep this agent as a renewed PROGENITOR (with updated count)
            # and spawn one more PROGENITOR
            successful_division = self._spawn_daughter(CancerSubtype.PROGENITOR, x, y)
            if successful_division:
                self.divisions_done += 1

            # If this cell has now reached Q total divisions, turn it into SENESCENT
            if self.divisions_done >= P.CancerCell_progDivMax:
                self.subtype = CancerSubtype.SENESCENT

    def _senescent_behavior(self, x, y):
        """
        SENESCENT cells cannot proliferate. They die at rate P.CancerCell_senescentDeathRate (1/sec).
        """
        if random.random() < P.CancerCell_senescentDeathRate * self.model.timestep:
            # Mark as dead and remove from grid and schedule
            self.model.safe_remove_agent(self)
            return

        # (Optional) Senescent cells could secrete TGFβ or other SASP factors:
        # self.model.tgfb_secretion_map[x, y] += P.SASP_rate

    def _spawn_daughter(self, subtype, x, y):
        """
        Helper: Place one daughter of the given subtype in a random empty neighbor.
        If no empty neighbor exists, no daughter is produced (contact inhibition).
        """
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return False

        new_pos = random.choice(empty)
        daughter = CancerCell(self.model._next_id(), self.model, subtype=subtype)

        # Daughter inherits the same PDL1 expressions as parent
        daughter.pdl1 = max(0.0, min(1.0, random.gauss(self.pdl1, P.PDL1_baseline_sd * 0.5)))
        
        # Progenitor -> progenitor: daughter shares the parent's division count (parent increments after),
        # so CancerCell_progDivMax caps the clone. Progenitors born from a stem cell start at 0.
        if subtype == CancerSubtype.PROGENITOR and self.subtype == CancerSubtype.PROGENITOR:
            daughter.divisions_done = self.divisions_done + 1
        if self.model.grid.is_cell_empty(new_pos):
            self.model.grid.place_agent(daughter, new_pos)
            self.model.schedule.add(daughter)
        return True

    def _migrate(self):
        """
        Move with probability p_move depending on subtype:
         - STEM:  p_move = 0.8
         - PROGENITOR or SENESCENT: p_move = 1.0
        If moving, pick one random Moore neighbor and step there if empty.
        """
        # Safety check for valid position
        if not hasattr(self, "pos") or self.pos is None:
            return
            
        # Determine movement probability
        if self.subtype == CancerSubtype.STEM:
            p_move = P.CancerCell_stemMoveProb
        else:
            p_move = P.CancerCell_MoveProb

        # Decide if cell migrates in this tick
        if random.random() >= p_move:
            return  # no movement this timestep

        # Gather all Moore neighbors (8 directions) excluding current cell
        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )
        # Filter to only the empty cells
        empty_neighbors = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty_neighbors:
            return  # nowhere to move

        # Choose one empty neighbor at random and move there
        new_pos = random.choice(empty_neighbors)
        self.model.grid.move_agent(self, new_pos)
    
class CD8DiffState(Enum):
    CD8TNAIVE = auto()
    CD8TACTIVATED = auto()
    CD8TMEMORY = auto()

class CD8ExhaustionState(Enum):
    CD8TPD1NEG = auto()
    CD8TEFFECTOR = auto()
    CD8TTERMINAL = auto()

class CD8TCell(Agent):
    """
    CD8+ TCell agent with:
      - Pre‐sampled lifespan (Normal draw).
      - IL-2–driven division after accumulating enough exposure.
      - Fixed‐interval division spacing (≥ 2 ticks = 12 h).
      - Maximum of 4 divisions.
      - Constant IL-2 secretion.
      - Fixed‐probability migration (no chemotaxis).
    """

    def __init__(self, unique_id, model, diff_state=None, exhaustion_state=None):
        super().__init__(unique_id, model)

        # Initialize diff_state as naive if not provided (new cell)
        if diff_state is None:
            self.diff_state = CD8DiffState.CD8TNAIVE
        else:
            self.diff_state = diff_state # use provided state (e.g., from division)
        
        # If diff_state is naive, exhaustion_state should be not exhausted; otherwise, default to EFFECTOR if not provided
        if self.diff_state == CD8DiffState.CD8TNAIVE:
            self.exhaustion_state = CD8ExhaustionState.CD8TPD1NEG
        else:
            self.exhaustion_state = CD8ExhaustionState.CD8TEFFECTOR
        
        self.activation_age = 0.0
        self.time_since_kill = 1e10   # start ready to kill
        self.kill_cooldown = P.TCD8_kill_cooldown

        # 1) Sample a "death‐time" (seconds) from N(mean, sd), clamp at ≥ 0.
        raw = random.gauss(P.TCD8_lifespanMean, P.TCD8_lifespanSD)
        self.lifespan = max(raw, 0.0)

        # 2) Initialize internal variables
        self.age = 0.0                        # in seconds
        self.IL2_accum = 0.0                  # accumulated IL-2 exposure (molecules·s)
        self.divisions_done = 0               # how many times this cell has divided
        self.time_since_last_div = 0.0
        self.commitment_checked = False

        # 3) Track exhaustion
        self.pd1             = P.PD1_baseline   # surface PD-1 level [0–1]
        self.exhaustion_signal = 0.0            # cumulative PD-1 signaling received
        self.exhaustion_level  = 0.0            # functional exhaustion [0–1]

        # 4) Mark as alive
        self.alive = True
        self.can_exhaust = False
        if random.random() < P.how_exhausted:
            self.can_exhaust = True
        self.primed = False   # exhaustion-primed recruit (TCF1+ PD-1+ progenitor from draining lymph node)

    def step(self):
        """
        Each ABM tick (duration = model.timestep seconds):
         1) Age + check for death by lifespan.
         2) Accumulate local IL-2; check for division conditions.
         3) If still alive, secrete IL-2.
         4) Move with probability TCELL_MIG_PROB.
         5) (Optional) Attempt to kill any co-located CancerCell via exhaustion‐based kill.
        """
        # Check if agent has a valid position
        if not hasattr(self, "pos") or self.pos is None:
            return
            
        x, y = self.pos

        # ---- 1) Age and lifespan‐based death ----
        self.age += self.model.timestep
        if self.age >= self.lifespan:
            self.model.safe_remove_agent(self)
            return
        
        if self.diff_state != CD8DiffState.CD8TNAIVE:
            self.activation_age += self.model.timestep

        # Determine if the naive cell is ready to be activated based on tumor proximity (TCR activation) and IL-2 concentration
        if self.diff_state == CD8DiffState.CD8TNAIVE:
            x, y = self.pos

            neighbors = self.model.grid.get_neighborhood(
                self.pos, moore=True, include_center=False
            )

            N_tumor = 0
            for nx, ny in neighbors:
                if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                    continue
                occupant = self.model.grid[nx][ny]
                if isinstance(occupant, CancerCell) and occupant.alive:
                    N_tumor += 1

            # Normalize tumor signal (0 → 1)
            tumor_signal = N_tumor / len(neighbors) if neighbors else 0.0

            if N_tumor > 0:

                local_IL2 = self.model.IL2_field[x, y]
                mean_IL2 = np.mean(self.model.IL2_field) + 1e-12

                IL2_signal = local_IL2 / (local_IL2 + mean_IL2)
                # Activation probability (TCR and IL2-driven)
                combined_signal = tumor_signal * (1 + P.k_cytokine_CD8 * IL2_signal)

                p_activate = 1 - math.exp( -self.model.timestep * P.k_TCR_activation * combined_signal)
                if random.random() < p_activate:
                    self.diff_state = CD8DiffState.CD8TACTIVATED
                    self.activation_age = 0.0

        # Activated cell remains activated (driven by commitment delay) before differentiating
        if self.diff_state == CD8DiffState.CD8TACTIVATED:
            self.model.IFNg_secretion_map[x, y] += P.IFNg_release * (1 - self.exhaustion_level) * self.model.timestep   # exhausted cells lose IFNg production
            if (self.activation_age > P.cd8_commitment_delay and not self.commitment_checked):
                self.commitment_checked = True
                r = random.random()
                # The cell becomes a memory T cell with probability p_memory_diff, dies with probability p_death_diff, or remains activated otherwise.
                if r < P.p_memory_diff:
                    self.diff_state = CD8DiffState.CD8TMEMORY
                elif r < P.p_memory_diff + P.p_death_diff:
                    self.model.safe_remove_agent(self)
                    return

        # ---- 2) Accumulate IL-2 exposure and attempt division ----
        local_IL2 = self.model.IL2_field[x, y]  # (molecules/µm³)
        self.IL2_accum += local_IL2 * self.model.timestep

        # Consume IL2 based on differentiation state
        if self.diff_state != CD8DiffState.CD8TNAIVE: # All CD8 activated T cells will consume same amount of IL2
            self.model.IL2_consumption_map[x, y] += (P.k_IL2_uptake * local_IL2 * self.model.timestep)

        # --- PD-1 upregulation with activation (tumor signal as a proxy for antigen stimulation) ---
        if self.can_exhaust:
            # PD1 Expression
            if self.diff_state == CD8DiffState.CD8TNAIVE:
                pd1_target = P.PD1_baseline

            elif self.diff_state == CD8DiffState.CD8TACTIVATED:
                pd1_target = 1.0

            else:  # memory
                pd1_target = 0.5

            self.pd1 += (
                P.k_PD1_upregulation
                * (pd1_target - self.pd1)
                * self.model.timestep
            )

            self.pd1 = np.clip(self.pd1, P.PD1_baseline, 1.0)

            # Chronic antigen (TCR) stimulation from neighboring cancer cells drives exhaustion;
            # PD-1/PD-L1 engagement amplifies it but is not required
            if self.diff_state != CD8DiffState.CD8TNAIVE:

                chronic_signal = 0.0

                neighbors = self.model.grid.get_neighborhood(
                                                    self.pos,
                                                    moore=True,
                                                    include_center=False
                                                )

                for nx, ny in neighbors:

                    occupant = self.model.grid[nx][ny]

                    if (isinstance(occupant, CancerCell) and occupant.alive):
                        chronic_signal += P.w_TCR_exhaustion + self.pd1 * occupant.pdl1   # antigen contact x (w_TCR + PD-1·PD-L1)

                # Exhaustion signal
                self.exhaustion_signal += (
                                P.k_PD1_signaling
                                * chronic_signal
                                - P.k_exhaustion_recovery
                                * self.exhaustion_signal
                            ) * self.model.timestep
                
                self.exhaustion_signal = np.clip(self.exhaustion_signal, 0.0, 1.0)

                # Exhaustion level 
                self.exhaustion_level += (P.k_exhaustion_rate
                                            * (self.exhaustion_signal - self.exhaustion_level)
                                            * self.model.timestep)
                
                self.exhaustion_level = np.clip(self.exhaustion_level, 0.0, 1.0)
                
                self._update_exhaustion_state() 

        # Check if we have enough IL-2 exposure AND enough time since last division
        # AND haven't exceeded division limit.

        if self.exhaustion_state != CD8ExhaustionState.CD8TTERMINAL:
            
            # Changes to the IL2 threshold for divison
            if self.diff_state == CD8DiffState.CD8TACTIVATED:
                IL2_threshold = P.TCD8_prolif_IL2th * 0.5  # easier to divide
            elif self.diff_state == CD8DiffState.CD8TMEMORY:
                IL2_threshold = P.TCD8_prolif_IL2th * 0.75
            else:
                IL2_threshold = P.TCD8_prolif_IL2th
            
            # Changes threshold based on exhaustion level, more exhausted = higher threshold
            if self.exhaustion_state != CD8ExhaustionState.CD8TEFFECTOR:   # progenitor-exhausted (PD-1+ intermediate) divide without the penalty
                IL2_threshold *= (1 + self.exhaustion_level)

            if self.diff_state == CD8DiffState.CD8TACTIVATED:
                max_div = P.TCD8_div_limit_effector
            elif self.diff_state == CD8DiffState.CD8TMEMORY:
                max_div = P.TCD8_div_limit_memory
            else:
                max_div = 0 # Cannot divide if not activated or memory cells
            
            self.time_since_last_div += self.model.timestep
            if (
                self.IL2_accum >= IL2_threshold
                and self.time_since_last_div >= P.TCD8_div_Interval
                and self.divisions_done < max_div
            ):
                # Attempt to divide
                self._divide_if_possible()

        # ---- 3) Secrete IL-2 at rate IL2_release for dt seconds depending on differentiation state ----
        if self.diff_state == CD8DiffState.CD8TNAIVE:
            pass
        elif self.diff_state == CD8DiffState.CD8TMEMORY:
            self.model.IL2_secretion_map[x, y] += 0.25 * P.IL2_release * self.model.timestep
        else:
            self.model.IL2_secretion_map[x, y] += P.IL2_release * self.model.timestep

        # ---- 4) Migration (random walk) ----
        if random.random() < P.TCD8_moveProb and self.pos is not None:
            self._migrate()

        # ---- 5) Attempt to kill co-located cancer cells ----
        if self.pos is not None:
            self.time_since_kill += self.model.timestep
            self._attempt_kill()

    def advance(self):
        """For SimultaneousActivation compatibility"""
        pass

    def _update_exhaustion_state(self):
        # Terminal exhaustion is stable (epigenetically fixed): once reached, no recovery of
        # state or level. Intermediate cells can still recover via k_exhaustion_recovery.
        if self.exhaustion_state == CD8ExhaustionState.CD8TTERMINAL:
            self.exhaustion_level = max(self.exhaustion_level, P.exhaustion_threshold_term)
            return
        if self.exhaustion_level <= P.exhaustion_threshold_eff:
            self.exhaustion_state = CD8ExhaustionState.CD8TPD1NEG
        elif self.exhaustion_level <= P.exhaustion_threshold_term:
            self.exhaustion_state = CD8ExhaustionState.CD8TEFFECTOR
        else:
            # Above the terminal threshold: commit to terminal at rate k_terminal_commit; until then the
            # cell stays progenitor-exhausted (PD-1+, counted exhausted, can still divide)
            p_term = 1.0 - math.exp(-P.k_terminal_commit * self.model.timestep)
            if random.random() < p_term:
                self.exhaustion_state = CD8ExhaustionState.CD8TTERMINAL
            else:
                self.exhaustion_state = CD8ExhaustionState.CD8TEFFECTOR

    def _divide_if_possible(self):
        """
        Spawn a daughter at a random empty Moore neighbor, reset IL-2 accumulation,
        update division count & time_since_last_div.  If no empty neighbor, do nothing
        (contact inhibition)—the exposure remains accumulated (could divide next tick).
        """
        if self.diff_state == CD8DiffState.CD8TNAIVE:
            return # Naive cells do not divide until activated
        
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return  # no space to divide; IL2 accumulation stays until next tick

        new_pos = random.choice(empty)

        daughter = CD8TCell(
            self.model._next_id(),
            self.model,
            diff_state=self.diff_state
        )
        
        if hasattr(self, "exhaustion_state"):
            daughter.exhaustion_state = self.exhaustion_state
            daughter.exhaustion_level = self.exhaustion_level
            daughter.exhaustion_signal = self.exhaustion_signal
            daughter.can_exhaust = self.can_exhaust
            daughter.primed = self.primed
            daughter.pd1 = self.pd1

        self.model.grid.place_agent(daughter, new_pos)
        self.model.schedule.add(daughter)

        # Reset parent's IL-2 accumulator and record division
        self.IL2_accum = 0.0
        self.divisions_done += 1
        daughter.divisions_done = self.divisions_done   # shared replicative history: div limit caps the clone, not each cell
        self.time_since_last_div = 0.0

    def _choose_weighted_position(self, neighbors):
        weights = []
        cx, cy = self.pos

        for nx, ny in neighbors:
            if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                weights.append(0.0)
                continue

            n_tumor = 0

            # Looks around candidate positions
            local_neigh = self.model.grid.get_neighborhood((nx, ny), moore=True, include_center=True, radius = 2)

            for tx, ty in local_neigh:
                if not (0 <= tx < self.model.width and 0 <= ty < self.model.height):
                    continue

                occupant = self.model.grid[tx][ty]

                if isinstance(occupant, CancerCell) and occupant.alive:
                    n_tumor += 1

            weights.append(n_tumor + 1e-6)

        total = sum(weights)

        if total <= 0:
            return random.choice(neighbors)

        return random.choices(neighbors, weights=weights, k=1)[0]

    def _migrate(self):
        """
        Move towards tumor concentration, otherwise random:
         If no empty neighbors, do not move.
        """
        if not hasattr(self, "pos") or self.pos is None:
            return
            
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return
        
        new_pos = self._choose_weighted_position(empty)
        
        self.model.grid.move_agent(self, new_pos)

    def _attempt_kill(self):
        if not hasattr(self, "pos") or self.pos is None:
            return

        if self.diff_state == CD8DiffState.CD8TNAIVE:
            return

        # ---- Compute effective cooldown ----
        effective_cooldown = self.kill_cooldown

        if self.diff_state == CD8DiffState.CD8TMEMORY:
            effective_cooldown *= 4

        if self.exhaustion_state == CD8ExhaustionState.CD8TTERMINAL:
            effective_cooldown *= (1 + 2*self.exhaustion_level)

        # ---- Enforce cooldown ----
        if self.time_since_kill < effective_cooldown:
            return

        # ---- Find ONE target ----
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)

        targets = []
        for cx, cy in neighbors:
            if 0 <= cx < self.model.width and 0 <= cy < self.model.height:
                target = self.model.grid[cx][cy]
                if isinstance(target, CancerCell) and target.alive:
                    targets.append(target)

        if not targets:
            return

        target = random.choice(targets)
        tx, ty = target.pos

        # ---- Count neighbors of tumor and PD1 signal ----
        cancer_neigh = self.model.grid.get_neighborhood((tx, ty), moore=True, include_center=False)
        
        N_CD8 = 0
        N_MDSC = 0
        # N_M1 = 0
        N_totNeighbor = len(cancer_neigh)

        for nx, ny in cancer_neigh:
            if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                continue

            occupant = self.model.grid[nx][ny]

            if isinstance(occupant, CD8TCell) and occupant.alive:
                N_CD8 += 1
            elif isinstance(occupant, MDSC) and occupant.alive:
                N_MDSC += 1
            # elif isinstance(occupant, Macrophage) and occupant.alive and occupant.subtype == MacSubtype.M1:
            #     N_M1 += 1  # M1 macrophages contribute to tumor killing

        frac_CD8 = N_CD8 / float(N_totNeighbor) if N_totNeighbor > 0 else 0.0

        # ---- Local suppression ----
        x, y = self.pos

        H_MDSC = N_MDSC / (N_MDSC**P.n_hill_MDSC_TCD8 + P.k_hill_MDSC_TCD8**P.n_hill_MDSC_TCD8)

        H_PD1 = self.exhaustion_level

        # # ---- Killing rate ----
        # Expected kills this step (rate x timestep); converted to a probability below
        p_kill = P.k_TCD8_killing * self.model.timestep * (frac_CD8 * (1.0 - P.MDSC_supp_max * H_MDSC))

        if P.how_exhausted > 0:
            p_kill *= (1-H_PD1)

        if (self.diff_state == CD8DiffState.CD8TACTIVATED
                and self.exhaustion_state == CD8ExhaustionState.CD8TPD1NEG
                and not self.primed):   # boost only for fresh, non-exhausted effectors
            p_kill *= 2.0

        if self.exhaustion_state == CD8ExhaustionState.CD8TTERMINAL:
            p_kill *= P.terminal_kill_factor
        
        p_kill = 1.0 - math.exp(-p_kill)

        if random.random() < p_kill:
            target.alive = False
            self.model.safe_remove_agent(target)
            self.time_since_kill = 0.0
            return

class CD4DiffState(Enum):
    CD4THELPER = auto()
    CD4TREG  = auto()
    CD4TNAIVE = auto()
    CD4TACTIVATED = auto()
    
class CD4TCell(Agent):
    """
    CD4+ TCell agent with:
      - Thelper or Treg diff_states
      - Pre‐sampled lifespan (Normal draw).
      - Standard division time: once a day
      - Maximum of 4 divisions.
      - Arg1-induced Treg differentiation
      - Constant Arg1, TGFb secretion.
      - Fixed‐probability migration (no chemotaxis).
    """

    def __init__(self, unique_id, model, diff_state=None):
        super().__init__(unique_id, model)

        # Initial state
        if diff_state is None:
            self.diff_state = CD4DiffState.CD4TNAIVE
        else:
            self.diff_state = diff_state

        # Track time since activation
        self.activation_age = 0.0

        # 2) Sample a lifespan (seconds) from Normal(mean, sd), clamp at ≥ 0
        raw = random.gauss(P.TCD4_lifespanMean, P.TCD4_lifespanSD)
        self.lifespan = max(raw, 0.0)
        self.age = 0.0  # in seconds

        # 3) Division recording
        self.divisions_done = 0
        # Minimum number of ticks between divisions (24h / dt)
        #self.min_div_ticks = int((24 * 3600.0) / self.model.dt)
        self.time_since_last_div = 0.0

        # 4) Alive flag
        self.alive = True

    def step(self):
        if not hasattr(self, "pos") or self.pos is None:
            return
        x, y = self.pos

        # ---- 1) Age-based death ----
        self.age += self.model.timestep

        if self.age >= self.lifespan:
            self.model.safe_remove_agent(self)
            return
        
        # Determine if the naive cell is ready to be activated based on macrophage proximity
        if self.diff_state == CD4DiffState.CD4TNAIVE:
            x, y = self.pos

            neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)

            N_M1 = 0

            for nx, ny in neighbors:
                if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                    continue

                occupant = self.model.grid[nx][ny]
                
                if isinstance(occupant, Macrophage) and occupant.alive:
                    if occupant.subtype == MacSubtype.M1:
                        N_M1 += 1

            # Normalize M1 signal (0 → 1)
            signal_M1 = N_M1 / len(neighbors) if neighbors else 0.0

            if N_M1 > 0:

                mean_IL12 = np.mean(self.model.IL12_field) + 1e-12
                local_IL12 = self.model.IL12_field[x, y]
                IL12_signal = local_IL12 / (local_IL12 + mean_IL12)
                combined_signal = signal_M1 * (1 + P.k_cytokine_CD4 * IL12_signal)

                p_activate = 1 - math.exp( - self.model.timestep * P.k_TCR_activation * combined_signal)

                if random.random() < p_activate:
                    self.diff_state = CD4DiffState.CD4TACTIVATED
                    self.activation_age = 0.0

        # Consume IL2 based on differentiation state
        local_IL2 = self.model.IL2_field[x, y]
        local_IL12 = self.model.IL12_field[x, y]
        local_Arg1 = self.model.Arg1_field[x, y]
        # Consume IL2 based on differentiation state
        if self.diff_state == CD4DiffState.CD4TACTIVATED or self.diff_state == CD4DiffState.CD4THELPER:
            self.model.IL2_consumption_map[x, y] += (P.k_IL2_uptake * local_IL2 * self.model.timestep)
            self.model.IL12_consumption_map[x, y] += (2*P.k_IL12_uptake * local_IL12 * self.model.timestep)
        elif self.diff_state == CD4DiffState.CD4TREG: # Higher IL2 consumption for Tregs
            self.model.IL2_consumption_map[x, y] += (2*P.k_IL2_uptake * local_IL2 * self.model.timestep)
            self.model.IL12_consumption_map[x, y] += (P.k_IL12_uptake * local_IL12 * self.model.timestep)
        if self.diff_state != CD4DiffState.CD4TNAIVE:
            self.activation_age += self.model.timestep

        # Activated cell remains activated (driven by commitment delay) before differentiating
        if self.diff_state == CD4DiffState.CD4TACTIVATED:
            if self.activation_age > P.cd4_commitment_delay:
                local_TGFb = self.model.TGFb_field[x, y]
                p_Treg = local_TGFb / (local_TGFb + P.EC50_TGFb_Treg)

                r = random.random()

                if r < P.p_contraction:
                    self.model.safe_remove_agent(self)
                    return

                elif r < P.p_contraction + p_Treg:
                    self.diff_state = CD4DiffState.CD4TREG

                else:
                    self.diff_state = CD4DiffState.CD4THELPER

        # ---- 3) Proliferation (induced by Arg1 or IL2)
        local_Arg1 = self.model.Arg1_field[x, y]

        Arg1_signal = local_Arg1 / (local_Arg1 + P.EC50_Arg1_Treg)

        local_IL2 = self.model.IL2_field[x, y]
        self.time_since_last_div += self.model.timestep

        if self.diff_state == CD4DiffState.CD4THELPER:
            IL2_signal = local_IL2 / (local_IL2 + P.EC50_IL2_Helper)
            if self.activation_age > 10*24*3600:
                p_death = 1 - math.exp(-P.TCD4_death_rate * self.model.timestep)
                if random.random() < p_death:
                    self.model.safe_remove_agent(self)
                    return
            p_div = 1 - math.exp(-P.k_TCD4_div * self.model.timestep * IL2_signal)
            if (self.time_since_last_div >= P.TCD4_div_Interval
                and self.divisions_done < P.CD4_DIVISION_LIMIT
                and random.random() <= p_div
                ):
                # Attempt to divide
                self._divide_if_possible()
                
        elif self.diff_state == CD4DiffState.CD4TREG:
            IL2_signal = local_IL2 / (local_IL2 + P.EC50_IL2_Treg)
            if self.activation_age > 20*24*3600:
                p_death = 1 - math.exp(-P.TCD4_death_rate * self.model.timestep)
                if random.random() < p_death:
                    self.model.safe_remove_agent(self)
                    return
                
            # Arg1-induced Treg proliferation
            p_div = 1 - math.exp( -P.k_Arg1_Treg_div * self.model.timestep * Arg1_signal * IL2_signal)
            if (self.time_since_last_div >= P.TCD4_div_Interval
                and self.divisions_done < P.CD4_DIVISION_LIMIT
                and random.random() <= p_div
                ):
                # Attempt to divide
                self._divide_if_possible()

        # ---- 4) Secretion ----
        if self.diff_state == CD4DiffState.CD4TACTIVATED:
            # weak early secretion
            self.model.IL2_secretion_map[x, y] += 0.25 * P.IL2_release * self.model.timestep
        elif self.diff_state == CD4DiffState.CD4THELPER:
            # Thelper secretes IL-2 and IFNg
            self.model.IL2_secretion_map[x, y] += P.IL2_release * self.model.timestep
            self.model.IFNg_secretion_map[x, y] += P.IFNg_release * self.model.timestep
        elif self.diff_state == CD4DiffState.CD4TREG:
            # Treg secretes IL10, Arg1 and TGFb
            self.model.IL10_secretion_map[x, y] += P.IL10_release_Treg * self.model.timestep
            # self.model.Arg1_secretion_map[x, y] += P.Arg1_release * self.model.timestep
            self.model.TGFb_secretion_map[x, y] += P.TGFb_release_Treg * self.model.timestep

        # ---- 5) Migration (random walk) ----
        if random.random() < P.TCD4_moveProb:
            self._migrate()

    def advance(self):
        """For SimultaneousActivation compatibility"""
        pass

    def _divide_if_possible(self):
        """
        If there's at least one empty Moore neighbor, spawn a daughter with same diff_state.
        Reset division clock and increment divisions_done. If no empty neighbor, skip.
        """
        if self.diff_state == CD4DiffState.CD4TNAIVE:
            return # Naive cells do not divide

        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return

        new_pos = random.choice(empty)
        daughter = CD4TCell(self.model._next_id(), self.model, diff_state = self.diff_state)
        daughter.activation_age = max(self.activation_age, P.cd4_commitment_delay)
        self.model.grid.place_agent(daughter, new_pos)
        self.model.schedule.add(daughter)

        self.divisions_done += 1
        daughter.divisions_done = self.divisions_done   # shared replicative history (was parent's count before increment)
        self.time_since_last_div = 0.0
   
    def _choose_weighted_position(self, neighbors, field):
        weights = []
        cx, cy = self.pos

        for nx, ny in neighbors:
            if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                weights.append(0.0)
                continue

            val = field[nx, ny]
            current = field[cx, cy]

            weights.append(max(0.0, val - current))

        total = sum(weights)

        if total <= 0:
            return random.choice(neighbors)

        return random.choices(neighbors, weights=weights, k=1)[0]

    def _migrate(self):
        """
        Move towards a high IL2 field if high concentration, otherwise random:
         If no empty neighbors, do not move.
        """
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return

        new_pos = self._choose_weighted_position(empty, self.model.IL2_field)
        self.model.grid.move_agent(self, new_pos)

class MDSC(Agent):
    """
    MDSC agent with:
      - Pre‐sampled lifespan (Normal draw).
      - Constant Arg1, NO, IL10 secretion.
      - Migrates to CCL2 gradient (chemotaxis) with probability p_move.
    """

    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)

        # 1) Sample a lifespan (seconds) from Normal(mean, sd), clamp at ≥ 0
        raw = random.gauss(P.MDSC_lifespanMean, P.MDSC_lifespanSD)
        self.lifespan = max(raw, 0.0)
        self.age = 0.0  # in seconds

        # 2) Alive flag
        self.alive = True

    def step(self):
        if not hasattr(self, "pos") or self.pos is None:
            return
        x, y = self.pos

        # ---- 1) Age-based death ----
        self.age += self.model.timestep
        if self.age >= self.lifespan:
            self.model.safe_remove_agent(self)
            return

        # ---- 2) Secretion and consumption ----
        self.model.Arg1_secretion_map[x, y] += P.Arg1_release * self.model.timestep
        self.model.IL10_secretion_map[x, y] += P.IL10_release_M * self.model.timestep
        # self.model.NO_secretion_map[x, y] += P.NO_release * self.model.timestep

        local_CCL2 = self.model.CCL2_field[x, y]
        self.model.CCL2_consumption_map[x, y] += (P.k_CCL2_uptake * local_CCL2 * self.model.timestep)

        # ---- 3) Migration (random walk) ----
        if random.random() < P.MDSC_moveProb:
            self._migrate()

    def advance(self):
        """For SimultaneousActivation compatibility"""
        pass
    
    def _choose_weighted_position(self, neighbors, field):
        weights = []
        cx, cy = self.pos

        for nx, ny in neighbors:
            if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                weights.append(0.0)
                continue

            val = field[nx, ny]
            current = field[cx, cy]

            weights.append(max(0.0, val - current))

        total = sum(weights)

        if total <= 0:
            return random.choice(neighbors)

        return random.choices(neighbors, weights=weights, k=1)[0]

    def _migrate(self):
        """
        Move towards a higher CCL2 field if high concentration, otherwise random:
         If no empty neighbors, do not move.
        """
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return
        new_pos = self._choose_weighted_position(empty, self.model.CCL2_field)
        self.model.grid.move_agent(self, new_pos)


class MacSubtype(Enum):
    M1 = auto()
    M2 = auto()

class Macrophage(Agent):
    """
    Macrophage agent with:
      1) Two subtypes: M1 and M2
      2) Pre-sampled lifespan from Normal(mean, sd)
      3) M1↔M2 polarization based on local cytokines
      4) M1 phagocytoses neighboring CancerCell agents
      5) M1 secretes IL-12 and IFNγ; M2 secretes TGFβ and IL-10
      6) Moves randomly with probability 0.5 per tick
    """

    def __init__(self, unique_id, model, subtype=None):
        super().__init__(unique_id, model)

        # 1) Assign subtype: default to M1 unless specified
        if subtype is None:
            self.subtype = MacSubtype.M1
        else:
            self.subtype = subtype

        # 2) Sample a lifespan (seconds) from Normal(mean, sd), clamp ≥ 0
        raw = random.gauss(P.Mac_lifespanMean, P.Mac_lifespanSD)
        self.lifespan = max(raw, 0.0)
        self.age = 0.0  # in seconds

        # 3) Alive flag
        self.alive = True

    def step(self):
        if not hasattr(self, "pos") or self.pos is None:
            return
        x, y = self.pos

        # --- 1) Age‐based death ---
        self.age += self.model.timestep
        if self.age >= self.lifespan:
            self.model.safe_remove_agent(self)
            return

        # --- 2) Polarization ---
        self._polarization()

        # --- 3) Phagocytosis (only M1) ---
        if self.subtype == MacSubtype.M1:
            self._attempt_kill()

        # --- 4) Secretion ---
        if self.subtype == MacSubtype.M1:
            # M1 secretes IL-12 and IFNγ
            self.model.IL12_secretion_map[x, y] += P.IL12_release * self.model.timestep
            self.model.IFNg_secretion_map[x, y] += P.IFNg_release * self.model.timestep
            # self.model.NO_secretion_map[x, y] += P.NO_release * self.model.timestep
        else:
            # M2 secretes VEGFA, TGFβ and IL-10
            self.model.VEGFA_secretion_map[x, y] += P.VEGFA_release_M2 * self.model.timestep
            self.model.TGFb_secretion_map[x, y] += P.TGFb_release_M2 * self.model.timestep
            self.model.IL10_secretion_map[x, y] += P.IL10_release_M * self.model.timestep

        # --- 5) Migration (random walk) ---
        if random.random() < P.Mac_moveProb:
            self._migrate()

    def advance(self):
        """For SimultaneousActivation compatibility"""
        pass
            
    def _polarization(self):
        if not hasattr(self, "pos") or self.pos is None:
            return
        x, y = self.pos
        dt = self.model.timestep
        
        # M1 → M2 rate increases with local TGFβ and IL-10
        # M2 → M1 rate increases with local IL-12 and IFNγ

        local_TGFb = self.model.TGFb_field[x, y]
        local_IL10 = self.model.IL10_field[x, y]
        local_IL12 = self.model.IL12_field[x, y]
        local_IFNg = self.model.IFNg_field[x, y]

        if self.subtype == MacSubtype.M1:
            # Compute instantaneous rate r_M1→M2:
            MM_TGFb = local_TGFb / (local_TGFb + P.EC50_TGFb_M2)
            MM_IL10 = local_IL10 / (local_IL10 + P.EC50_IL10_M2)
            alpha_M2 = P.k_Mac_M2_pol * MM_TGFb * MM_IL10

            # Convert to probability
            p_M1_to_M2 = 1.0 - math.exp(-alpha_M2 * self.model.timestep)
            if random.random() < p_M1_to_M2:
                self.subtype = MacSubtype.M2
                # Skip M1 behaviors this tick if switching
                return

        elif self.subtype == MacSubtype.M2:  # currently M2
            # Compute instantaneous rate r_M2→M1:
            MM_IL12 = local_IL12 / (local_IL12 + P.EC50_IL12_M1)
            MM_IFNg = local_IFNg / (local_IFNg + P.EC50_IFNg_M1)
            alpha_M1 = P.k_Mac_M1_pol * MM_IL12 * MM_IFNg
                
            p_M2_to_M1 = 1.0 - math.exp(-alpha_M1 * self.model.timestep)
            if random.random() < p_M2_to_M1:
                self.subtype = MacSubtype.M1
                # Skip M2 behaviors this tick if switching
                return

    def _attempt_kill(self):
        if not hasattr(self, "pos") or self.pos is None:
            return
        x, y = self.pos
        M1_neigh_coords = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        
        for cx, cy in M1_neigh_coords:
            # Check bounds
            if not (0 <= cx < self.model.width and 0 <= cy < self.model.height):
                continue
                
            target = self.model.grid[cx][cy]
            if isinstance(target, CancerCell) and target.alive: # found target
                
                # Count M1s in target cell neighborhood
                cancer_neigh = self.model.grid.get_neighborhood((cx, cy), moore=True, include_center=True)
                N_M1 = 0
                N_totNeighbor = len(cancer_neigh)

                for nx, ny in cancer_neigh:
                    if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                        continue
                    occupant = self.model.grid[nx][ny]
                    if isinstance(occupant, Macrophage) and occupant.subtype == MacSubtype.M1 and occupant.alive:
                        N_M1 += 1

                ## Compute probability of killing
                local_IL10 = self.model.IL10_field[x, y]
                
                H_IL10 = 1.0 / (1.0 + (P.IC50_IL10_phago / max(local_IL10, 1e-12)) ** P.n_hill_IL10_phago) # Prevent division by 0
                alpha = P.k_M1_phago * (N_M1 / float(N_totNeighbor)) * (1.0 - H_IL10)
                p_kill = 1.0 - math.exp(-self.model.timestep * alpha)
                
                if random.random() < p_kill:
                    target.alive = False
                    self.model.safe_remove_agent(target)
                    return
   
    def _choose_weighted_position(self, neighbors, field):
        weights = []
        cx, cy = self.pos

        for nx, ny in neighbors:
            if not (0 <= nx < self.model.width and 0 <= ny < self.model.height):
                weights.append(0.0)
                continue

            val = field[nx, ny]
            current = field[cx, cy]

            weights.append(max(0.0, val - current))

        total = sum(weights)

        if total <= 0:
            return random.choice(neighbors)

        return random.choices(neighbors, weights=weights, k=1)[0]

    def _migrate(self):
        """
        Move towards a field if high concentration, otherwise random:
            - M1: move towards higher IL-12
            - M2: move towards higher TGFb
         If no empty neighbors, do not move.
        """
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        empty = [pos for pos in neighbors if self.model.grid.is_cell_empty(pos)]
        if not empty:
            return

        if self.subtype == MacSubtype.M1:
            new_pos = self._choose_weighted_position(empty, self.model.IL12_field)
        elif self.subtype == MacSubtype.M2:
            new_pos = self._choose_weighted_position(empty, self.model.TGFb_field)

        self.model.grid.move_agent(self, new_pos)