import numpy as np
import matplotlib.pyplot as plt


def generate_rds(height=300, width=600, dot_prob=0.5, disparity=10):
    """
    Generate a Random Dot Stereogram (RDS) as an anaglyph image for red/cyan glasses.
    The object is a tree shape (triangular canopy + rectangular trunk) that pops out at the specified disparity depth.
    Positive disparity makes the object appear closer (popping out).
    """
    # Create left image: random dots (0: black, 1: white)
    left = (np.random.rand(height, width) < dot_prob).astype(float)

    # Right image starts as a copy of left
    right = np.copy(left)

    # Tree parameters
    center_x = width // 2
    canopy_top_y = 50
    canopy_bottom_y = 220
    canopy_top_width = 20
    canopy_base_width = 200
    trunk_top_y = canopy_bottom_y
    trunk_bottom_y = height
    trunk_width = 40

    # Apply disparity shift to the tree in the right image
    for y in range(height):
        x_start = None
        x_end = None
        if canopy_top_y <= y < canopy_bottom_y:
            # Triangular canopy, widening towards the base
            rel = (y - canopy_top_y) / (canopy_bottom_y - canopy_top_y)
            # use a different name to avoid shadowing the image 'width'
            obj_width = canopy_top_width + rel * (canopy_base_width - canopy_top_width)
            x_start = int(center_x - obj_width / 2)
            x_end = int(x_start + obj_width)
        elif trunk_top_y <= y < trunk_bottom_y:
            # Rectangular trunk
            x_start = int(center_x - trunk_width / 2)
            x_end = int(x_start + trunk_width)

        if x_start is None:
            continue  # No object in this row

        # Shift the object segment left by disparity.
        # Use an integer pixel shift (round disparity). If fractional/sub-pixel
        # shifts are desired, replace this with an interpolation-based shift.
        shift_px = int(round(disparity))
        shifted_start = x_start - shift_px
        shifted_end = x_end - shift_px

        # Ensure no out-of-bounds (adjust disparity if needed for larger values)
        if shifted_start < 0 or shifted_end > width:
            raise ValueError(f"Disparity {disparity} too large for row {y}")

        # Copy the original object dots to the shifted position in right image
        right[y, shifted_start:shifted_end] = left[y, x_start:x_end]

        # Fill the gap on the right with new random dots
        gap_start = shifted_end
        gap_end = x_end
        right[y, gap_start:gap_end] = (
            np.random.rand(gap_end - gap_start) < dot_prob
        ).astype(float)

    # Create anaglyph image: left in red, right in cyan (green + blue)
    anaglyph = np.zeros((height, width, 3))
    anaglyph[:, :, 0] = left  # Red channel: left image
    anaglyph[:, :, 1] = right  # Green channel: right image
    anaglyph[:, :, 2] = right  # Blue channel: right image

    return anaglyph


# Generate and save variations with different depths (disparities)
disparities = [5, 10, 15, 20, 25]  # Different depth levels
for disp in disparities:
    img = generate_rds(disparity=disp)
    plt.figure(figsize=(10, 5))
    plt.imshow(img)
    plt.axis("off")
    plt.savefig(
        f"rds_tree_depth_{disp}.png", bbox_inches="tight", pad_inches=0, dpi=100
    )
    plt.close()

print("Generated RDS tree variations saved as 'rds_tree_depth_X.png' files.")
