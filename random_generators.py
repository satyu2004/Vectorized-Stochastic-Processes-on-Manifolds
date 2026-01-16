import torch
torch.set_default_dtype(torch.float64)
# from Sphere import sphere_math
import torus_math
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt




def normal_velocities(num_vectors, radius=0.1):
  """
  Generates a batch of vectors distributed uniformly in a disk of radius 1 using PyTorch.

  Args:
    num_vectors: The number of vectors to generate.

  Returns:
    A PyTorch tensor of shape (num_vectors, 2) containing the generated vectors.
  """

  radii = radius * torch.sqrt(torch.rand(num_vectors, dtype=torch.float64))  # Square root for uniform area distribution
  angles = 2 * torch.pi * torch.rand(num_vectors)
  x = radii * torch.cos(angles)
  y = radii * torch.sin(angles)

  return torch.stack((x, y), dim=1)


def generate(initial_points,
            inside_criterion,
            immersion,
            process='brownian',
            batch_size=10000,
            n_steps=100,
            v_scale=0.1,
            noise_scale=0.01,
            rtol=1e-10,
            atol=1e-12
            ):

      from geodesic_solver import Immersed_Manifold
      manifold = Immersed_Manifold(immersion)

      N = initial_points.shape[0]
      V, pos =  torch.zeros((N, n_steps+1, 2), dtype=torch.float64), torch.zeros((N, n_steps+1, 2), dtype=torch.float64)
      V_pt = torch.zeros((N, 2), dtype=torch.float64) # Save intermediate parallel transported velocities
      pos[:,0] = initial_points


      # Sampling initial velocity candiates
      # Compute Jacobian at this point
      def random_velocities(start_pts, v_scale):
        jacobians = manifold.compute_partial_derivatives(start_pts).transpose(1,2)
        pinvs = torch.linalg.pinv(jacobians)

        #Find its QR Decomposition
        Q,_ = torch.linalg.qr(jacobians)

        # Sample small vector in the plane
        N = start_pts.shape[0]
        small_vectors = normal_velocities(N, radius=v_scale).unsqueeze(-1)
        random_tangents_3d = torch.bmm(Q, small_vectors)
        random_tangents = torch.bmm(pinvs, random_tangents_3d).squeeze(-1)
        V = random_tangents

        # V_3d = random_tangents_3d.squeeze()

        # return V, V_3d
        return V

      # V_pt = random_velocities(initial_points, v_scale=v_scale)
   

      def ar1():
            """
              Args:
                X0: initial points (tensor of shape (N,2))
                n_steps: number of steps
                v_scale: maximum distance by which you can jump

              Returns:
                V: velocities in chart (tensor of shape (N, n_steps, 2))
                pos: positions in chart (tensor of shape (N, n_steps, 2))
                V_3d: velocities in 3d space (tensor of shape (N, n_steps, 3))
                pos_3d: positions in 3d space (tensor of shape (N, n_steps, 3))
            """


            V_pt = random_velocities(initial_points, v_scale=v_scale)


            # Noise
            delta = noise_scale # Noise scale


            for i in tqdm(range(n_steps)):
              start_pts = pos[:, i]
              
              # Initialize finalized status
              finalized = torch.zeros(N, dtype=torch.bool)
              counter = 0

              jacobians = manifold.compute_partial_derivatives(start_pts).transpose(1,2)
              pinvs = torch.linalg.pinv(jacobians)

              initial_pick = True
              while True:
                print("Entering while loop")
                unfinalized = ~finalized
                
                if initial_pick:
                  noise = random_velocities(start_pts[unfinalized], v_scale=noise_scale)
                  V_prospective = V_pt[unfinalized] + noise
                  initial_pick = False
                else:
                  V_prospective = random_velocities(start_pts[unfinalized], v_scale=v_scale)

                pos_prospective = pos[unfinalized, i] + V_prospective

                # Check if the prospective position is within the chart
                # inside = inside_criterion(pos_prospective)
                inside = (pos_prospective[:, 0] >= 0) & (pos_prospective[:, 0] <= 2 * np.pi) & (pos_prospective[:, 1] >= 0) & (pos_prospective[:, 1] <= 2 * np.pi)
                N_inside = inside.sum().item()

                if N_inside > 0:
                  print(f"N_inside: {N_inside}")
                  finalized_indices = torch.where(unfinalized)[0]  # Get indices of finalized elements
                  valid_indices = finalized_indices[inside]
                  V[valid_indices,i+1] = V_prospective[inside]
                  print(f"V_prospective[inside]: {V_prospective[inside].shape}, pos[valid_indices, i]: {pos[valid_indices, i].shape}")
                  # # Plot base points and prospective vectors
                  # import matplotlib.pyplot as plt
                  # bases = pos[valid_indices, i].detach().cpu().numpy()
                  # vecs = V_prospective[inside].detach().cpu().numpy()
                  # plt.figure()
                  # plt.quiver(bases[:,0], bases[:,1], vecs[:,0], vecs[:,1],
                  #        angles='xy', scale_units='xy', scale=1, color='C0', width=0.003)
                  # plt.scatter(bases[:,0], bases[:,1], color='C1', s=10)
                  # plt.gca().set_aspect('equal', adjustable='box')
                  # plt.title(f'Step {i} prospective vectors ({N_inside} shown)')
                  # plt.xlim(0, 2*np.pi)
                  # plt.ylim(0, 2*np.pi)
                  # plt.xlabel('chart dim 0')
                  # plt.ylabel('chart dim 1')
                  # plt.show()
                  exp_and_pt = manifold.exp(pos[valid_indices, i], V_prospective[inside], rtol=rtol, atol=atol)
                  pos_2d, V_pt_2d = exp_and_pt[:,:2], exp_and_pt[:,2:]

                  pos[valid_indices,i+1] = pos_2d.cpu()
                  V_pt[valid_indices] = V_pt_2d.cpu()
                  (finalized[unfinalized]) = inside

                  counter = finalized.sum().item()
                  print(f"Step {i}: Finalized {counter} out of {N} points.")
                if counter >= N:
                    break



            return V[:,1:], pos[:,1:]

      def brownian():
            """
              Args:
                initial_points: initial points (tensor of shape (N,2))
                n_steps: number of steps
                v_scale: maximum distance by which you can jump

              Returns:
                V: velocities in chart (tensor of shape (N, n_steps, 2))
                pos: positions in chart (tensor of shape (N, n_steps, 2))
                V_3d: velocities in 3d space (tensor of shape (N, n_steps, 3))
                pos_3d: positions in 3d space (tensor of shape (N, n_steps, 3))
            """



            delta = noise_scale # Noise scale


            for i in tqdm(range(n_steps)):
              start_pts = pos[:, i]

              
              # Initialize finalized status
              finalized = torch.zeros(N, dtype=torch.bool)
              counter = 0

              jacobians = manifold.compute_partial_derivatives(start_pts).transpose(1,2)
              pinvs = torch.linalg.pinv(jacobians)

              initial_pick = True
              while True:
                unfinalized = ~finalized
                

                V_prospective = random_velocities(start_pts[unfinalized], v_scale=v_scale)


                pos_prospective = pos[unfinalized, i] + V_prospective

                # Check if the prospective position is within the fundamental domain [0,2\pi]x[0,2\pi]
                inside = inside_criterion(pos_prospective)
                N_inside = inside.sum().item()

                #   break
                if N_inside > 0:
                  finalized_indices = torch.where(unfinalized)[0]  # Get indices of finalized elements
                  valid_indices = finalized_indices[inside]

                  V[valid_indices,i+1] = V_prospective[inside]

                  exp_and_pt = manifold.exp(pos[valid_indices, i], V_prospective[inside], rtol=rtol, atol=atol)
                  pos_2d, V_pt_2d = exp_and_pt[:,:2], exp_and_pt[:,2:]

                  pos[valid_indices,i+1] = pos_2d.cpu()


                  (finalized[unfinalized]) = inside

                  counter = finalized.sum().item()
                  
                if counter >= N:
                    break



            return V[:,1:], pos[:,1:]

      if process=='ar1':
        return ar1()
      elif process=='brownian':
        return brownian()

# if __name__ == "__main__":

#   import torch
#   torch.set_default_dtype(torch.float64)

#   from tqdm import tqdm

#   import numpy as np
#   # from scipy.stats import uniform_direction
#   import torus_math
#   # import random_generators #local

#   process = 'AR1'
#   surface = 'Torus'

#   path = f'{surface}/{process}/'

#   # Check if the directory exists, if not, create it
#   import os
#   if os.path.exists(path):
#       print(f'{path} exists. Saving...')
#   else:
#       os.makedirs(path)
#       print(f'Created directory {path}.')

#   n = 10 # Sequence Length
#   N = 100 # Batch Size
#   v_scale = 0.1 # Scale parameter for velocities
#   noise_scale = 0.01 # Scale parameter for noise

#   # For torchdiffeq
#   rtol = 1e-10
#   atol = rtol/100

#   # Pick initial point
#   # X0_3d = torch.tensor(uniform_direction.rvs(3, size=N))
#   # X0_3d[:,2] = -1 * torch.abs(X0_3d[:,2])
#   # X0 = sphere_math.chart(X0_3d)
#   X0 = torch.rand((N,2), dtype=torch.float64)*2*np.pi


#   V, pos = ar1_trajectories(X0, n_steps=n,
#                             v_scale=v_scale, noise_scale=noise_scale,
#                             rtol=rtol, atol=atol
#                             )
#   # V, pos = contained_random_trajectories(X0, n_steps=n, v_scale=v_scale)  # V, pos = random_trajectories(X0, n_steps=n, v_scale=v_scale)
  


#   torch.save(X0, f'{path}/X0.pt')
#   torch.save(V, f'{path}/V.pt')
#   torch.save(pos, f'{path}/pos.pt')

#   X0_loaded = torch.load(f'{path}/X0.pt')
#   print(f"X0.shape:{X0.shape}")