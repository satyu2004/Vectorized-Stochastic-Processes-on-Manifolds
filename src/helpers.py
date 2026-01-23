def visualize_surface(inside_criterion, immersion, bounding_box):
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # registers 3d projection

    # build a uniform grid in the bounding box
    dim = bounding_box.shape[1]
    n_grid = 200
    grids = [torch.linspace(bounding_box[0, i].item(), bounding_box[1, i].item(), n_grid) for i in range(dim)]
    mesh = torch.meshgrid(*grids)
    pts = torch.stack([m.reshape(-1) for m in mesh], dim=-1)  # (n_grid**dim, dim)

    # evaluate which points are inside and select them
    inside_mask = inside_criterion(pts)
    inside_pts = pts[inside_mask]
    if inside_pts.shape[0] == 0:
        print("No points inside the chart.")
        return

    import matplotlib.tri as mtri

    xy = inside_pts.detach().cpu().numpy()
    if xy.shape[0] < 3:
        print("Not enough points to build a continuous surface.")
    else:
        x, y = xy[:, 0], xy[:, 1]
        tri = mtri.Triangulation(x, y)

        # evaluate immersion for coloring and 3D surface
        immersed_np = immersion(inside_pts).detach().cpu().numpy()
        import matplotlib.colors as mcolors

        # use the same scalar field and colormap as the 2D chart (immersed z)
        z_vals = immersed_np[:, 2]
        norm = mcolors.Normalize(vmin=z_vals.min(), vmax=z_vals.max())
        cmap = plt.cm.get_cmap('plasma')

        # compute a color per triangle by averaging vertex values for consistent coloring
        tri_z = z_vals[tri.triangles].mean(axis=1)
        tri_facecolors = cmap(norm(tri_z))
        # plot continuous 2D surface (colored by immersed z)
        fig_cont = plt.figure(figsize=(12, 6))
        ax2d_cont = fig_cont.add_subplot(1, 2, 1)
        ax2d_cont.tripcolor(tri, immersed_np[:, 2], shading='gouraud', cmap='plasma')
        ax2d_cont.triplot(tri, color='k', linewidth=0.2, alpha=0.25)
        ax2d_cont.set_title("Chart")
        ax2d_cont.set_aspect('equal', adjustable='box')

        # plot continuous immersed 3D surface using same triangulation connectivity
        ax3d_cont = fig_cont.add_subplot(1, 2, 2, projection='3d')
        ax3d_cont.plot_trisurf(immersed_np[:, 0],
                                immersed_np[:, 1],
                                immersed_np[:, 2],
                                triangles=tri.triangles,
                                cmap='viridis',
                                linewidth=0.2,
                                antialiased=True)
        ax3d_cont.set_title("Immersed surface")
        plt.show()
