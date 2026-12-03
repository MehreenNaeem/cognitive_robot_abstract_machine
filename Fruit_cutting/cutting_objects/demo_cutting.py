"""
The PR2 cuts the apple and the upright avocado of
``objects_files_reader/mj_object_read.py`` with a knife on the apartment's kitchen
island, and each falls apart into two pieces where the knife cut it, shown in the
cramera viewer.

Run it with ``cramera-live``; the viewer shows the world of the plan executor the demo
creates.
"""

from __future__ import annotations

import os

from coraplex.datastructures.enums import CuttingTechnique
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.tool_based import CuttingAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
    SetGripperAction,
)
from coraplex.testing import attach_tool
from cramera_bridge.coraplex_backend import CoraplexBackendRegistration
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from experiments.tool_based_actions.simple_demo.demo_world import (
    BASE_POSITION_XYZ,
    CUT_MOUNT,
    parse_object,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose2D
from Fruit_cutting.objects_files_reader.mj_object_read import (
    AppleParts,
    AvocadoParts,
    mjcf_object_specification,
)
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    ObjectSide,
    TorsoState,
)
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Avocado,
    CuttingKnife,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification

# %% the apartment with the apple and the avocado on the kitchen island

here = os.path.dirname(os.path.abspath(__file__))
world = WorldSpecification.from_urdf(
    os.path.join(here, "..", "..", "coraplex", "resources", "worlds", "apartment.urdf")
).create_world()
with world.modify_world():
    WorldReasoner(world).reason()

# the apple's origin is its bottom centre, put on the island's countertop
apple = mjcf_object_specification(
    name="Apple",
    mjcf_file=os.path.join(here, "..", "resources", "apple_mjcf", "apple.xml"),
    semantic_annotation_type=Apple,
    parts=list(AppleParts),
).spawn(
    world,
    parent=None,
    parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(2.4, 2.8, 0.947),
)

# the avocado stands on its wide end, its tip facing up, on the robot's right of the apple
avocado = mjcf_object_specification(
    name="Avocado",
    mjcf_file=os.path.join(here, "..", "resources", "avocado_mjcf", "avocado.xml"),
    semantic_annotation_type=Avocado,
    parts=list(AvocadoParts),
    upright_side=ObjectSide.FRONT,
).spawn(
    world,
    parent=None,
    parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(2.4, 2.0, 0.947),
)

# %% the PR2 holding a knife in its right gripper

RobotSpecification(
    semantic_annotation_type=PR2,
    localization_pose=HomogeneousTransformationMatrix.from_xyz_rpy(1.1, 2.2, 0),
).spawn(world)
robot = world.get_semantic_annotations_by_type(PR2)[0]
knife = CuttingKnife(
    root=attach_tool(world, robot.right_arm, parse_object("big-knife.stl"), CUT_MOUNT)
)
with world.modify_world():
    world.add_semantic_annotation(knife)

# %% the PR2's plan: cutting the apple and the avocado in half, which then fall apart, and parking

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
            SetGripperAction(
                gripper_configuration=robot.right_arm.end_effector.default_configuration(
                    GripperState.CLOSE
                )
            ),
            ParkArmsAction(arms=robot.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            NavigateAction(
                planar_goal_pose=Pose2D.from_xy_yaw(
                    *BASE_POSITION_XYZ[:2], reference_frame=world.root
                )
            ),
            CuttingAction(
                object_to_cut=apple.peel.root,
                object_to_split=apple,
                arm=robot.right_arm,
                tool=knife,
                technique=CuttingTechnique.HALVING,
                starting_side=ObjectSide.FRONT,
            ),
            CuttingAction(
                object_to_cut=avocado.peel.root,
                object_to_split=avocado,
                arm=robot.right_arm,
                tool=knife,
                technique=CuttingTechnique.HALVING,
                starting_side=ObjectSide.LEFT,
            ),
            ParkArmsAction(arms=robot.all_arms),
        ]
    )
    statechart = Statechart(context=context)
    statechart.add_node(node=plan)

    executor.compile(statechart=statechart)
    executor.execute()
    executor.close()

    for piece in [
        *world.get_semantic_annotations_by_type(Apple),
        *world.get_semantic_annotations_by_type(Avocado),
    ]:
        print(
            f"{piece.name.name}: parts "
            f"{[(type(part).__name__, part.root.name.name) for part in piece.parts]}"
        )
