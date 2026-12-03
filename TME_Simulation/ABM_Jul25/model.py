# model.py

from mesa import Model
from mesa.space import SingleGrid
from mesa.datacollection import DataCollector
import numpy as np
import math
import random

from ABM_Jul25.agents import (
    CancerCell, CancerSubtype,
    CD8TCell, CD8DiffState, CD8ExhaustionState,
    CD4TCell, CD4DiffState,
    MDSC,
    Macrophage, MacSubtype
    )
from ABM_Jul25.grid_utils import update_diffusion_over_timestep
import ABM_Jul25.params as P


class SimultaneousActivation:
    """
    A two‐phase activation scheduler for Mesa agents.
    In each tick:
      1) Call every agent's step() to compute "next state" (buffered).
      2) Call every agent's advance() to apply those buffered changes.
    """
    def __init__(self, model):
        self.model = model
        self.agents = []
        self.time = 0

    def add(self, agent):
        """Add an agent to the scheduler."""
        if agent not in self.agents:
            self.agents.append(agent)

    def remove(self, agent):
        """Remove an agent from the scheduler."""
        if agent in self.agents:
            self.agents.remove(agent)

    def step(self):
        """
        Execute one tick:
          1) Loop through agents in insertion order and call step().
          2) Then loop through agents in the same order and call advance().
          3) Clean up dead agents.
        """
        # Create a copy of the agents list to avoid modification during iteration
        agents_copy = self.agents.copy()
        
        # Phase 1: every agent "thinks" (buffers its actions)
        for agent in agents_copy:
            if hasattr(agent, 'step') and getattr(agent, 'alive', True):
                try:
                    agent.step()
                except Exception as e:
                    print(f"Agent crashed: {e}")
                    if hasattr(self.model, "safe_remove_agent"):
                        self.model.safe_remove_agent(agent)
        
        # Phase 2: every agent "applies" its buffered actions
        for agent in agents_copy:
            if hasattr(agent, 'advance') and getattr(agent, 'alive', True):
                try:
                    agent.advance()
                except Exception as e:
                    print(f"Agent advance crashed: {e}")
                    if hasattr(self.model, "safe_remove_agent"):
                        self.model.safe_remove_agent(agent)

        # Phase 3: Clean up dead agents
        self.agents = [agent for agent in self.agents if getattr(agent, 'alive', True)]

        self.time += 1

class ABM_Model(Model):
    """
    ABM Model of TME evolution: ref. Zhang et al. (2024).
    - Maintains grids for agents and diffusible fields.
    - Executes agent.step() for all agents each tick.
    - Updates diffusible fields via reaction–diffusion
    """
    def __init__(
        self,
        width: int = P.grid_width,
        height: int = P.grid_height,
        initial_tumor_cells: int = 100,
        initial_CD8Tcells: int = 20,
        initial_CD4Tcells: int = 30,
        initial_macrophages: int = 30,
        initial_MDSC: int = 10,
    ):
    
        super().__init__()
        self.width  = width
        self.height = height
        self.timestep = P.timestep
    
        self._current_id = 0

        # 1) Create a SingleGrid: each grid contains only one cell
        self.grid = SingleGrid(width, height, torus=False)

        # 2) Scheduler: SimultaneousActivation ensures all agents read the same fields before updating them
        self.schedule = SimultaneousActivation(self)

        # 3) Initialize diffusible fields (2D NumPy arrays)
        self.Arg1_field     = np.zeros((width, height))
        self.CCL2_field     = np.zeros((width, height))
        self.IFNg_field     = np.zeros((width, height))
        self.IL2_field     = np.zeros((width, height))
        self.IL10_field     = np.zeros((width, height))
        self.IL12_field     = np.zeros((width, height))
        # self.NO_field     = np.zeros((width, height))
        #self.O2_field     = np.zeros((width, height))
        self.TGFb_field     = np.zeros((width, height))
        self.VEGFA_field     = np.zeros((width, height))

        # 4) Initialize secretion maps (reset to zero each step)
        self.Arg1_secretion_map     = np.zeros((width, height))
        self.CCL2_secretion_map     = np.zeros((width, height))
        self.IFNg_secretion_map     = np.zeros((width, height))
        self.IL2_secretion_map     = np.zeros((width, height))
        self.IL10_secretion_map     = np.zeros((width, height))
        self.IL12_secretion_map     = np.zeros((width, height))
        # self.NO_secretion_map     = np.zeros((width, height))
        #self.O2_secretion_map     = np.zeros((width, height))
        self.TGFb_secretion_map     = np.zeros((width, height))
        self.VEGFA_secretion_map     = np.zeros((width, height))
     
        # 5) Initialize consumption maps (reset to zero each step)
        self.Arg1_consumption_map     = np.zeros((width, height))
        self.CCL2_consumption_map     = np.zeros((width, height))
        self.IFNg_consumption_map     = np.zeros((width, height))
        self.IL2_consumption_map     = np.zeros((width, height))
        self.IL10_consumption_map     = np.zeros((width, height))
        self.IL12_consumption_map     = np.zeros((width, height))
        # self.NO_consumption_map     = np.zeros((width, height))
        #self.O2_consumption_map     = np.zeros((width, height))
        self.TGFb_consumption_map     = np.zeros((width, height))
        self.VEGFA_consumption_map     = np.zeros((width, height))

        # 6) Place initial agents at random positions
        self.initialize_cells(
            initial_tumor_cells,
            initial_CD8Tcells,
            initial_CD4Tcells,
            initial_MDSC,
            initial_macrophages
        )

        # 7) DataCollector: track number of each agent type over time
        self.datacollector = DataCollector(
            model_reporters={
                "CancerCellCount": lambda m: m.count_agents(CancerCell),
                "CD8TCount":     lambda m: m.count_agents(CD8TCell),
                "CD4TCount":       lambda m: m.count_agents(CD4TCell),
                "MacCount":       lambda m: m.count_agents(Macrophage),
                "MDSCCount":       lambda m: m.count_agents(MDSC)
            }
        )

        self.running = True

    def count_agents(self, agent_type):
        """
        Count alive agents of the given type in the current schedule.
        """
        count = sum(
            1
            for agent in self.schedule.agents
            if isinstance(agent, agent_type) and getattr(agent, "alive", True)
        )
        return count

    def count_cell_type(self, agent_type, **filters):
        count = 0

        for agent in self.schedule.agents:
            if not isinstance(agent, agent_type):
                continue
            if not getattr(agent, "alive", True):
                continue

            match = True
            for attr, value in filters.items():
                if getattr(agent, attr, None) != value:
                    match = False
                    break

            if match:
                count += 1

        return count
        
    def _next_id(self):
        """Return the next available ID for a new agent."""
        self._current_id += 1
        return self._current_id

    def safe_remove_agent(self, agent):
        """Safely remove an agent from grid and schedule."""
        try:
            if agent.pos is not None:
                self.grid.remove_agent(agent)
            agent.pos = None
            agent.alive = False
            if agent in self.schedule.agents:
                self.schedule.remove(agent)
        except Exception:
            agent.alive = False

    def step(self):
        """
        1) Zero out all secretion maps.
        2) Let each agent execute its step (secretion + movement + interactions).
        3) Update each diffusible field via reaction–diffusion (Eq. S1).
        4) Collect data, check stopping criteria.
        """
        # ---- 1) Clear secretion and consumption maps ----
        self.Arg1_secretion_map[:]     = 0.0
        self.CCL2_secretion_map[:]     = 0.0
        self.IFNg_secretion_map[:]     = 0.0
        self.IL2_secretion_map[:]      = 0.0
        self.IL10_secretion_map[:]     = 0.0
        self.IL12_secretion_map[:]     = 0.0
        # self.NO_secretion_map[:]       = 0.0
        #self.O2_field[:]     = 0.0
        self.TGFb_secretion_map[:]     = 0.0
        self.VEGFA_secretion_map[:]    = 0.0
        
        self.Arg1_consumption_map[:]     = 0.0
        self.CCL2_consumption_map[:]     = 0.0
        self.IFNg_consumption_map[:]     = 0.0
        self.IL2_consumption_map[:]      = 0.0
        self.IL10_consumption_map[:]     = 0.0
        self.IL12_consumption_map[:]     = 0.0
        # self.NO_consumption_map[:]       = 0.0
        #self.O2_consumption_map[:]     = 0.0
        self.TGFb_consumption_map[:]     = 0.0
        self.VEGFA_consumption_map[:]    = 0.0
        
        # ---- 2) Agent actions: secretion, intracellular ODEs, movement, interactions ----
        self.schedule.step()

        # ---- 3) Reaction–Diffusion updates for each field (Eq. S1) ----
        self._update_diffusion()

        # ---- 4) Recruit immune cells to empty grids
        self._recruitment()

        # ---- 5) Data collection and stopping criterion ----
        self.datacollector.collect(self)
              
        # Stops running if no tumor cells remain alive 
        if self.count_agents(CancerCell) == 0:
            self.running = False

        # Removes dead agents from the grid and schedule
        for x in range(self.width):
            for y in range(self.height):
                occ = self.grid[x][y]
                if occ and not getattr(occ, "alive", True):
                    self.grid.remove_agent(occ)

    def _recruitment(self):
        dt = self.timestep
        # Recruit CD8T, CD4T, MDSC, or macs to empty grids by individual rates
        for x in range(self.width):
            for y in range(self.height):
                if not self.grid.is_cell_empty((x, y)):
                    continue
        
                # 1) Compute each subtype's "per‐tick" rate at this (x,y)
                local_CCL2 = self.CCL2_field[x, y]
                local_IFNg = self.IFNg_field[x, y]

                # T-cell recruitment depends on local IFNg
                # Use IFNg to scale T cell recruitment
                IFNg_max = np.max(self.IFNg_field)
                IFNg_factor = local_IFNg / (IFNg_max + 1e-12) # Local IFNg relative to max in grid

                alpha_CD8 = P.k_TCD8_rec * IFNg_factor
                alpha_CD4 = P.k_TCD4_rec * IFNg_factor

                p_CD8T_rec = 1.0 - math.exp(-alpha_CD8 * dt)
                p_CD4T_rec = 1.0 - math.exp(-alpha_CD4 * dt)

                # Macrophage and MDSC recruitment depends on CCL2
                p_Mac_rec = 1.0 - math.exp(-P.k_Mac_rec * dt)
                alpha_MDSC = P.k_MDSC_rec_base + P.k_MDSC_rec_max * local_CCL2 / (local_CCL2 + P.EC50_CCL2_MDSC_rec)
                p_MDSC_rec = 1.0 - math.exp(-alpha_MDSC * dt)
                
                # 2) Total "attempt" rate is either 1 or the sum of the probabilities
                p_total = min(1.0, p_CD8T_rec + p_CD4T_rec + p_Mac_rec + p_MDSC_rec)

                if p_total <= 0:
                    continue  # no recruitment possible
        
                # 3) Draw once: either "no recruit" or choose which type
                u = random.random()

                if u >= p_total:
                    continue  # no recruitment this tick at (x,y)
        
                # 4) Otherwise, pick which subtype by partitioning [0, p_total]
                threshold_cd8 = p_CD8T_rec
                threshold_cd4 = (p_CD8T_rec + p_CD4T_rec)
                threshold_mac = (p_CD8T_rec + p_CD4T_rec + p_Mac_rec)
                # (implicitly, if u < 1.0 it falls into MDSC interval next)
        
                if u < threshold_cd8:
                    new_cd8 = CD8TCell(self._next_id(), self, diff_state=CD8DiffState.CD8TACTIVATED)
                    if random.random() < P.f_CD8_rec_primed:
                        # Exhaustion-primed recruit (chronically primed in the draining lymph node):
                        # PD-1 high with partial exhaustion BELOW the counting threshold, so it still
                        # needs tumor contact here to become exhausted
                        new_cd8.primed = True
                        new_cd8.can_exhaust = True
                        new_cd8.pd1 = 1.0
                        new_cd8.exhaustion_level = random.uniform(0.0, P.exhaustion_threshold_eff)
                        new_cd8.exhaustion_signal = new_cd8.exhaustion_level
                        new_cd8._update_exhaustion_state()

                    self.grid.place_agent(new_cd8, (x, y))
                    self.schedule.add(new_cd8)
        
                elif u < threshold_cd4:
                    # recruit CD4 (20% chance Treg, 80% Thelper)
                    if random.random() < P.TCD4_Treg_frac:
                        new_cd4 = CD4TCell(self._next_id(), self, diff_state=CD4DiffState.CD4TREG)
                    else:
                        new_cd4 = CD4TCell(self._next_id(), self, diff_state=CD4DiffState.CD4THELPER)
                    self.grid.place_agent(new_cd4, (x, y))
                    self.schedule.add(new_cd4)
        
                elif u < threshold_mac:
                    # recruit Macrophage: M1:M2 = M1_M2_rec_ratio : 1, so P(M1) = r / (1 + r)
                    if random.random() < P.M1_M2_rec_ratio / (1.0 + P.M1_M2_rec_ratio):
                        new_mac = Macrophage(self._next_id(), self, subtype=MacSubtype.M1)
                    else:
                        new_mac = Macrophage(self._next_id(), self, subtype=MacSubtype.M2)
                    self.grid.place_agent(new_mac, (x, y))
                    self.schedule.add(new_mac)
        
                else:
                    # recruit MDSC
                    new_mdsc = MDSC(self._next_id(), self)
                    self.grid.place_agent(new_mdsc, (x, y))
                    self.schedule.add(new_mdsc)

    def _update_diffusion(self):
        # Arg1
        self.Arg1_field = update_diffusion_over_timestep(
            self.Arg1_field,
            self.Arg1_secretion_map,
            self.Arg1_consumption_map,
            P.D_Arg1,
            P.lambda_Arg1,
            P.delta_t_diffusion,
            self.timestep
        )
        # CCL2
        self.CCL2_field = update_diffusion_over_timestep(
            self.CCL2_field,
            self.CCL2_secretion_map,
            self.CCL2_consumption_map,
            P.D_CCL2,
            P.lambda_CCL2,
            P.delta_t_diffusion,
            self.timestep
        )
        # IFNg
        self.IFNg_field = update_diffusion_over_timestep(
            self.IFNg_field,
            self.IFNg_secretion_map,
            self.IFNg_consumption_map,
            P.D_IFNg,
            P.lambda_IFNg,
            P.delta_t_diffusion,
            self.timestep
        )
        # IL2
        self.IL2_field = update_diffusion_over_timestep(
            self.IL2_field,
            self.IL2_secretion_map,
            self.IL2_consumption_map,
            P.D_IL2,
            P.lambda_IL2,
            P.delta_t_diffusion,
            self.timestep
        )
        # IL10
        self.IL10_field = update_diffusion_over_timestep(
            self.IL10_field,
            self.IL10_secretion_map,
            self.IL10_consumption_map,
            P.D_IL10,
            P.lambda_IL10,
            P.delta_t_diffusion,
            self.timestep
        )
        # IL12
        self.IL12_field = update_diffusion_over_timestep(
            self.IL12_field,
            self.IL12_secretion_map,
            self.IL12_consumption_map,
            P.D_IL12,
            P.lambda_IL12,
            P.delta_t_diffusion,
            self.timestep
        )
        # NO
        # self.NO_field = update_diffusion_over_timestep(
        #     self.NO_field,
        #     self.NO_secretion_map,
        #     self.NO_consumption_map,
        #     P.D_NO,
        #     P.lambda_NO,
        #     P.delta_t_diffusion,
        #     self.timestep
        # )
        # TGFb
        self.TGFb_field = update_diffusion_over_timestep(
            self.TGFb_field,
            self.TGFb_secretion_map,
            self.TGFb_consumption_map,
            P.D_TGFb,
            P.lambda_TGFb,
            P.delta_t_diffusion,
            self.timestep
        )
        # VEGFA
        self.VEGFA_field = update_diffusion_over_timestep(
            self.VEGFA_field,
            self.VEGFA_secretion_map,
            self.VEGFA_consumption_map,
            P.D_VEGFA,
            P.lambda_VEGFA,
            P.delta_t_diffusion,
            self.timestep
        )
        # O2
        # self.O2_field = update_diffusion_over_timestep(
        #     self.O2_field,
        #     self.O2_secretion_map,
        #     self.O2_consumption_map,
        #     P.D_O2,
        #     P.lambda_O2,
        #     P.delta_t_diffusion,
        #     self.timestep
        # )

    def initialize_cells(
        self,
        initial_tumor_cells,
        initial_CD8Tcells,
        initial_CD4Tcells,
        initial_MDSC,
        initial_macrophages
    ):
        """
        Place initial agents in the grid:
          - Cluster tumor cells around a random center.
          - Other cell types are placed uniformly at random without overlap.
        """
        # Build and shuffle the list of all positions
        all_positions = [(x, y) for x in range(self.width) for y in range(self.height)]
        random.shuffle(all_positions)
    
        # --- a) Tumor cells: cluster around a random center ---
        # 1) Choose a random center for the tumor cluster
        center = all_positions.pop()  # last element after shuffle
        cx, cy = center
    
        # 2) Sort all positions by distance² from the center
        #    Include the center itself first
        all_positions.append(center)
        sorted_positions = sorted(
            all_positions,
            key=lambda pos: (pos[0] - cx)**2 + (pos[1] - cy)**2
        )
    
        # 3) Place tumor cells in the nearest available positions
        placed = 0
        for pos in sorted_positions:
            if placed >= initial_tumor_cells:
                break
            if not self.grid.is_cell_empty(pos):
                continue
            cancer = CancerCell(self._next_id(), self)
            self.grid.place_agent(cancer, pos)
            self.schedule.add(cancer)
            placed += 1
            # Remove used position from all_positions to avoid reuse
            if pos in all_positions:
                all_positions.remove(pos)
        
        # Re‐shuffle leftover positions before placing CD8, CD4, MDSC, Macs
        random.shuffle(all_positions)
    
        # --- b) CD8+ T cells ---
        for _ in range(min(initial_CD8Tcells, len(all_positions))):
            pos = all_positions.pop()
            if random.random() < P.f_CD8_init_exhausted:
                # Pre-existing, chronically stimulated CD8 (established tumor): activated,
                # already past commitment, PD-1 high, exhaustion above the counting threshold
                cd8tcell = CD8TCell(self._next_id(), self, diff_state=CD8DiffState.CD8TACTIVATED)
                cd8tcell.commitment_checked = True
                cd8tcell.can_exhaust = True
                cd8tcell.pd1 = 1.0
                cd8tcell.exhaustion_level = random.uniform(P.exhaustion_threshold_eff, 1.0)
                cd8tcell.exhaustion_signal = cd8tcell.exhaustion_level
                cd8tcell._update_exhaustion_state()
            else:
                cd8tcell = CD8TCell(self._next_id(), self)
            self.grid.place_agent(cd8tcell, pos)
            self.schedule.add(cd8tcell)
    
        # --- c) CD4+ T cells ---
        for _ in range(min(initial_CD4Tcells, len(all_positions))):
            pos = all_positions.pop()
            if random.random() < P.f_CD4_init_diff:
                # Pre-existing differentiated CD4 (established tumor), split as in recruitment
                if random.random() < P.TCD4_Treg_frac:
                    cd4tcell = CD4TCell(self._next_id(), self, diff_state=CD4DiffState.CD4TREG)
                else:
                    cd4tcell = CD4TCell(self._next_id(), self, diff_state=CD4DiffState.CD4THELPER)
            else:
                cd4tcell = CD4TCell(self._next_id(), self)
            self.grid.place_agent(cd4tcell, pos)
            self.schedule.add(cd4tcell)
    
        # --- d) MDSCs ---
        for _ in range(min(initial_MDSC, len(all_positions))):
            pos = all_positions.pop()
            mdsc = MDSC(self._next_id(), self)
            self.grid.place_agent(mdsc, pos)
            self.schedule.add(mdsc)
    
        # --- e) Macrophages: same M1:M2 ratio as recruitment, P(M1) = r / (1 + r) ---
        for _ in range(min(initial_macrophages, len(all_positions))):
            pos = all_positions.pop()
            if random.random() < P.M1_M2_rec_ratio / (1.0 + P.M1_M2_rec_ratio):
                subtype = MacSubtype.M1
            else:
                subtype = MacSubtype.M2
            mac = Macrophage(self._next_id(), self, subtype=subtype)
            self.grid.place_agent(mac, pos)
            self.schedule.add(mac)