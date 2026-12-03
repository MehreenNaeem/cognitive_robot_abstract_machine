"""
The PR2 carries a bowl from the counter onto the table in the apartment.

Runs in kinematic simulation against the apartment, so nothing on the network is
needed. The scene, the robot, the executor and the plan are set up step by step at the
bottom of this script, without a :class:`~coraplex.demonstrations.RobotDemonstration`.

The transport leaves the grasp and the standing pose open: each pair is tried out
before it is executed, and the first that succeeds is taken, as only some of the grasps
around the bowl's rim can be reached from where the robot may stand.
"""

from __future__ import annotations

import os
from enum import StrEnum

# from coraplex.demonstrations import RobotDemonstrationRosSession
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramera_bridge.command_line import wait_until_interrupted
from cramera_bridge.coraplex_backend import CoraplexBackendRegistration
from cramph.statechart import Statechart

# from cramph.visualization import RvizVisualization
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from Fruit_cutting.objects_files_reader.mj_object_read import (
    AppleParts,
    mjcf_object_specification,
)

from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Bowl,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner

# %% what the scene is built from


class ApartmentBody(StrEnum):
    """
    The apartment's own bodies the demonstration acts on.
    """

    ROOT = "apartment_root"
    """
    The apartment's root, which marks whether the scene was already populated.
    """

    MAIN_ISLAND = "island_countertop"


class SceneFile(StrEnum):
    """
    The files the scene is built from, under the coraplex resources.
    """

    APARTMENT = os.path.join("worlds", "apartment.urdf")
    BOWL = os.path.join("objects", "bowl.stl")

    @property
    def path(self) -> str:
        """
        :return: Where the file is read from, in the coraplex package next to this
            directory.
        """
        return os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "coraplex",
            "resources",
            self.value,
        )


# %% the bowl


def spawn_bowl(
    *, world: World, start: HomogeneousTransformationMatrix, parent_is: ApartmentBody
) -> Bowl:
    """
    Put the bowl where it starts and name it among the world's annotations.

    :param world: The world to spawn into.
    :param start: Where the bowl stands before the plan begins, in the world's frame.
    :return: The annotation of the spawned bowl.
    """
    name = Bowl.__name__
    SemanticAnnotationWithRootSpecification(
        name=name,
        semantic_annotation_type=Bowl,
        root_specification=BodySpecification.mesh(name, SceneFile.BOWL.path),
    ).spawn(
        world,
        parent=(None if parent_is is None else world.get_body_by_name(parent_is)),
        parent_T_self=start,
    )
    return world.get_semantic_annotations_by_type(Bowl)[0]


def bowl_target_location(
    *,
    world: World,
    along_table: float = 5.0,
    across_table: float = 3.3,
    height: float = 0.76,
    facing_yaw: float = 1.57,
) -> Pose:
    """
    :param world: The world the table stands in.
    :param along_table: Where along the table the bowl is laid, in meters.
    :param across_table: Where across the table the bowl is laid, in meters.
    :param height: How high the bowl's origin is laid so it rests on the table.
    :param facing_yaw: Which way the bowl faces once it has been laid down.
    :return: Where on the table the bowl is laid.
    """
    return Pose.from_xyz_rpy(
        along_table,
        across_table,
        height,
        yaw=facing_yaw,
        reference_frame=world.root,
    )


here = os.path.dirname(os.path.abspath(__file__))
# %% carrying the bowl onto the table

world = WorldSpecification.from_urdf(SceneFile.APARTMENT.path).create_world()
with world.modify_world():
    WorldReasoner(world).reason()

bowl = spawn_bowl(
    world=world,
    start=HomogeneousTransformationMatrix.from_xyz_rpy(-0.35, -0.04, 0.05),
    parent_is=ApartmentBody.MAIN_ISLAND,
)

mjcf_object_specification(
    name="Apple",
    mjcf_file=os.path.join(here, "resources", "apple_mjcf", "apple.xml"),
    semantic_annotation_type=Apple,
    parts=list(AppleParts),
).spawn(
    world,
    parent=None,
    parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(2.4, 2.0, 0.98),
)


RobotSpecification(
    semantic_annotation_type=PR2,
    localization_pose=HomogeneousTransformationMatrix.from_xyz_rpy(1.1, 2.5, 0),
).spawn(world)
robot = world.get_semantic_annotations_by_type(PR2)[0]

context = StatechartContext.with_extensions(
    world=world,
    extensions=[RobotAccess(robot=robot), StatementGrounding()],
)

with CoraplexBackendRegistration():
    executor = KinematicallySimulatedPlanExecutor(
        context=context,
        collision_avoidance=True,
    )

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=robot.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            TransportAction.from_graspable_by_closest_grasps(
                graspable=bowl,
                goal_pose=bowl_target_location(world=world),
                arm=robot.left_arm,
                context=context,
            ),
        ]
    )
    statechart = Statechart(context=context)
    statechart.add_node(node=plan)

    executor.compile(statechart=statechart)
    executor.execute()
    executor.close()
    # ros_session.stop()

    for step in plan.nodes:
        print(f"{step.name}: {step.life_cycle_state.name}")
    print(f"The bowl now stands on {bowl.root.parent_connection.parent.name}.")

    # keep the finished run published until Ctrl-C
    # wait_until_interrupted()
