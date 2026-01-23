import torch
torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import os

surface = 'Torus' # Name your surface here
process = 'ar1' # Choose your process here. Options: 'brownian', 'ar1'



# Define the coordinate chart and immersion functions for the surface here
def inside_criterion(pts):
    """
    Checks if a point x is inside the coordinate chart U.

    Parameters
    ----------
    x : Tensor
        Tensor of shape (..., dim)

    Returns
    -------
    Tensor
        Boolean tensor of shape (...,)
    
    Example Usage
    -----
    Modify this function according to the chart you are using.

    For rectangle with sides [0, a] x [0, b], you can do:
    x_ok = (X >= 0) & (X <= a)
    y_ok = (Y >= 0) & (Y <= b)
    return x_ok & y_ok

    For circle of radius r, you can do:
    r = torch.norm(pts, dim=-1)
    return r < radius
    """

    X, Y = pts[..., 0], pts[..., 1]
    
    # Example for rectangular chart:
    a, b = 2*torch.pi, 2*torch.pi
    x_ok = (X >= 0) & (X <= a)
    y_ok = (Y >= 0) & (Y <= b)
    return (x_ok & y_ok)

def immersion(pts):
    """
    Immersion map from coordinate chart U to the surface.

    Parameters
    ----------
    pts : Tensor
        Tensor of shape (..., dim)

    Returns
    -------
    Tensor
        Tensor of shape (..., surface_dim)
    
    Example Usage
    -----
    Modify this function according to the immersion you are using.

    For rectangle to torus immersion:
    x = (R + r * cos(y/r)) * cos(x/r)
    y = (R + r * cos(y/r)) * sin(x/r)
    z = r * sin(y/r)
    return torch.stack((x, y, z), dim=-1)
    """
    x, y = pts[..., 0], pts[..., 1]
    
    # Example for torus immersion:
    a, c = 1.0, 4.0  # Torus parameters

    X = (c + a * torch.cos(y)) * torch.cos(x)
    Y = (c + a * torch.cos(y)) * torch.sin(x)
    Z = a * torch.sin(y)
    return torch.stack(
        [X, Y, Z],
        dim=-1,
    ).to(device)

if __name__ == "__main__":
    from src.vectorized_stochastic_processes_on_manifolds.random_generators import generate
    
    # Check if the directory exists, if not, create it
    path = f'{surface}/{process}/'
    os.makedirs(path, exist_ok=True)
    import os
    if os.path.exists(path):
        print(f'{path} exists. Saving...')
    else:
        print(f'Created directory {path}.')



    n_steps = 20 # How many time steps do you want? (Sequence Length)
    batch_size = 4 # How many sample paths do you want? (Batch Size)

    v_scale = 0.1 # Scale parameter for velocities
    noise_scale = 0.01 # Scale parameter for noise in AR(1) process

    # Precision parameters for ODE solvers
    rtol = 1e-7 # Relative tolerance
    atol = rtol/100 # Absolute tolerance


    # Pick initial point
    initial_points = torch.rand((batch_size,2), dtype=torch.float64)*2*torch.pi


    velocities, positions = generate(process=process,
                                    initial_points=initial_points,
                                    inside_criterion=inside_criterion,
                                    immersion=immersion,
                                    batch_size=batch_size,
                                    n_steps=n_steps,
                                    v_scale=v_scale,
                                    noise_scale=noise_scale,
                                    rtol=rtol,
                                    atol=atol
                                    )
    


    torch.save(initial_points, f'{path}/initial_points.pt')
    torch.save(velocities, f'{path}/velocities.pt')
    torch.save(positions, f'{path}/positions.pt')

    initial_points_loaded = torch.load(f'{path}/initial_points.pt')
    print(f"initial_points.shape:{initial_points_loaded.shape}")