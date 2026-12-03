"""
Splits the apple of ``objects_files_reader/mj_object_read.py`` in the apartment into
free pieces with
:class:`~coraplex.robot_plans.actions.composite.object_splitting.ObjectSplitter`, shows
them in RViz and lets them fall onto the island's countertop.
"""

from __future__ import annotations

import os

from coraplex.demonstrations import RobotDemonstrationRosSession
from coraplex.robot_plans.actions.composite.object_splitting import ObjectSplitter
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from Fruit_cutting.objects_files_reader.mj_object_read import (
    AppleParts,
    mjcf_object_specification,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Apple
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification

# %% splitting the apple in the apartment

"""if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    world = WorldSpecification.from_urdf(
        os.path.join(
            here, "..", "..", "coraplex", "resources", "worlds", "apartment.urdf"
        )
    ).create_world()
    apple = mjcf_object_specification(
        name="Apple",
        mjcf_file=os.path.join(here, "..", "resources", "apple_mjcf", "apple.xml"),
        semantic_annotation_type=Apple,
        parts=list(AppleParts),
    ).spawn(
        world,
        parent=None,
        parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(2.75, 2.6, 0.98),
    )
    pieces = ObjectSplitter(
        world=world,
        whole=apple,
        number_of_pieces=2,
        connection_specification=Connection6DoFSpecification(),
    ).split()
    for piece in pieces:
        print(
            f"{piece.name.name}: parts "
            f"{[(type(part).__name__, part.root.name.name) for part in piece.parts]}"
        )

    # %% showing the world in RViz

    # the node is spun on a background thread; the publisher sends the world's tf tree and
    # its markers on /semworld/viz_marker until Ctrl-C
    ros_session = RobotDemonstrationRosSession.start("spliting_object_node")
    viz_marker_publisher = VizMarkerPublisher(_world=world, node=ros_session.node)

    # %% letting the pieces fall onto the island's countertop

    # the physics runs on a thread of its own and writes the pieces' poses into the world,
    # which the publisher above shows; simulation.stop_simulation() ends it
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_simulation()"""
