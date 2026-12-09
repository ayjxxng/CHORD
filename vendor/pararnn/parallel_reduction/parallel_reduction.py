#
#  For licensing see accompanying LICENSE file.
#  Copyright (C) 2025 Apple Inc. All Rights Reserved.
#  Modified for CHORD.
#

from enum import IntEnum
import typing as typ
from dataclasses import dataclass

import math
import torch

class NewtonTermination(IntEnum):
    MAX_ITERATIONS_REACHED = 0
    ABS_NORM_CONVERGED = 1
    REL_NORM_CONVERGED = 2


@dataclass
class NewtonConfig:
    max_its: int = 3         # stopping criterion 1: maximum number of its
    abs_tol: float = 0       # stopping criterion 2: achieved abs_tol ||f(xk)|| < abs_tol
    rel_tol: float = 0       # stopping criterion 3: achieved rel_tol ||f(xk)||/||f(x0)|| < rel_tol
    norm: str = 'inf'        # type of norm ||*|| considered for convergence
    omega_sor: float = 1.    # Successive-Over-Relaxation parameter (<1 stabilising; =1 vanilla Newton; >1 accelerating)
    verbose: int = 0


class ParallelSolve:
    @staticmethod
    def newton_solve(
            sol: torch.Tensor,
            compute_negative_residuals: typ.Callable,
            compute_jacobians: typ.Callable,
            linear_solve: typ.Callable,
            newton_config: NewtonConfig = NewtonConfig()
    ) -> typ.Tuple[torch.Tensor, int, NewtonTermination]:
        # def _get_residual_norm(residual: torch.Tensor) -> torch.Tensor:
        #     return torch.linalg.vector_norm(residual, dim=(1, 2), ord=float(newton_config.norm))
            
        # Initialise residuals
        # resnorms = torch.zeros(newton_config.max_its + 1, sol.shape[0], device=sol.device)
        
        
        # Main Newton its
        it = 0
        flag = NewtonTermination.MAX_ITERATIONS_REACHED
        for it in range(newton_config.max_its):
            
            rhs = compute_negative_residuals(sol)

            # Tolerance convergence check
            # resnorms[it] = _get_residual_norm(rhs)
            # if torch.all(resnorms[it] <= newton_config.abs_tol):
            #     flag = NewtonTermination.ABS_NORM_CONVERGED
            #     break
            # if it>0 and torch.all(resnorms[it] / resnorms[0] <= newton_config.rel_tol):
            #     flag = NewtonTermination.REL_NORM_CONVERGED
            #     break
            
            jacobians = compute_jacobians(sol)
            
            # Solve and update
            dsol = linear_solve(jacobians, rhs)
            sol = sol + newton_config.omega_sor * dsol
            
        
        return sol, it, flag
    
    @staticmethod
    def parallel_reduce(
            jacobians: torch.Tensor,    # (B),T,N?,N?
            rhs: torch.Tensor,          # (B),T,N?
            reduction_step: typ.Callable
    ) -> torch.Tensor:
        num_steps = (rhs.shape[-2]-1).bit_length()            # = ceil(log2(rhs.shape[-2]))
        for step in range(num_steps):
            jacobians, rhs = reduction_step(jacobians, rhs, step)
        return rhs
    
    @staticmethod
    def _reduction_step_dense(
            jacobians: torch.Tensor,    # (B),T,N,N
            rhs: torch.Tensor,          # (B),T,N
            step: int
    ) -> typ.Tuple[torch.Tensor, torch.Tensor]:
        """Generic parallel solve step with dense Jacobians"""
        # this defines the idx-distance between the eqs to be used for reduction
        idx = 1 << step     # = 2**step
        # reduction step
        rhs[..., idx:,:] -= torch.einsum('...tij,...tj->...ti', (jacobians[..., idx:,:,:], rhs[..., :-idx,:]))
        jacobians[..., idx:,:,:] = torch.einsum(
            '...tij,...tjk->...tik',
            -jacobians[..., idx:,:,:], jacobians[..., :-idx,:,:]
        )
        # set subdiagonals of first 2^i eqs to 0, just for safety
        # -> actually, this is necessary, because jac[0] can be \neq 0
        jacobians[..., :idx,:,:] = 0
        
        return jacobians, rhs
    
    @staticmethod
    def _reduction_step_diag(
            jacobians: torch.Tensor,    # (B),T,N
            rhs: torch.Tensor,          # (B),T,N
            step: int
    ) -> typ.Tuple[torch.Tensor, torch.Tensor]:
        """Generic parallel solve step with diagonal Jacobians"""
        # this defines the idx-distance between the eqs to be used for reduction
        idx = 1 << step     # = 2**step
        # reduction step
        rhs[..., idx:,:] -= jacobians[..., idx:,:] * rhs[..., :-idx,:]
        jacobians[..., idx:,:] = -jacobians[..., idx:,:] * jacobians[..., :-idx,:]
        
        # set subdiagonals of first 2^i eqs to 0, just for safety
        # -> actually, this is necessary, because jac[0] can be \neq 0
        jacobians[..., :idx,:] = 0
        
        return jacobians, rhs
    
    @staticmethod
    def _reduction_step_block_diag(
            jacobians: torch.Tensor,    # (B),T,m*N,m
            rhs: torch.Tensor,          # (B),T,m*N
            step: int
    ) -> typ.Tuple[torch.Tensor, torch.Tensor]:
        """Generic parallel solve step with Jacobians in a mxm block structure, each block being diagonal of same size"""
        # this defines the idx-distance between the eqs to be used for reduction
        idx = 1 << step     # = 2**step
        # reduction step
        # - rhs is
        # |00 01 02| |0|               |00 01 02|   |0 1 2|
        # |10 11 12| |1| = row_reduce( |10 11 12|(*)|0 1 2|  )
        # |20 21 22| |2|               |20 21 22|   |0 1 2|
        num_blocks = jacobians.shape[-1]
        block_size = math.ceil(jacobians.shape[-2]/num_blocks)

        rhs[..., idx:,:] -= torch.sum(
            jacobians[..., idx:,:,:] *
            rhs[..., :-idx,:].view(
                *rhs.shape[:-2], -1, num_blocks, block_size
            ).transpose(-1, -2).repeat(*([1]*len(rhs.shape[:-2])), 1, num_blocks, 1),
            dim=-1
        )
        # - A is similar, but with an extra dim to play with to perform the reduce
        jacobians[..., idx:,:,:] = -torch.sum(
            jacobians[..., idx:,:,:].unsqueeze(-3).expand(
                *([-1]*len(rhs.shape[:-2])), -1, jacobians.shape[-1],-1,-1
            ) *
            jacobians[..., :-idx,:,:].view(
                *jacobians.shape[:-3],-1,num_blocks,block_size,num_blocks
            ).transpose(-1,-3).repeat(*([1]*len(rhs.shape[:-2])),1,1,num_blocks,1),
            dim=-1
        ).transpose(-1,-2)
        
        # set subdiagonals of first 2^i eqs to 0, just for safety
        # -> actually, this is necessary, because jac[0] can be \neq 0
        jacobians[..., :idx,:,:] = 0

        return jacobians, rhs
    
    
    
