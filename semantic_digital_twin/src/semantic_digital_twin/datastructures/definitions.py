from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum, auto

import numpy
from numpy.typing import NDArray


class JointStateType(Enum): ...


class GripperState(JointStateType):
    """
    The states a gripper's joint states are labelled with.

    A gripper declares a :class:`~semantic_digital_twin.datastructures.joint_state.JointState`
    for each state it can be commanded into; specifications and motions select them by
    these members.
    """

    OPEN = auto()
    """
    The gripper's fully opened state.
    """

    CLOSE = auto()
    """
    The gripper's fully closed state, gripping with full stroke.
    """

    MEDIUM = auto()
    """
    A gripper configuration between open and close.
    """

    FLEXOPEN = auto()
    """
    A partially opened state commanded by an opening width rather than the full stroke.
    """

    FLEXCLOSE = auto()
    """
    A partially closed state commanded by an opening width rather than the full stroke.
    """


class TorsoState(JointStateType):
    HIGH = auto()
    MID = auto()
    LOW = auto()


class StaticJointState(JointStateType):
    PARK = auto()


class JointName(StrEnum):
    """
    The names a robot's description gives its joints.
    """


# %% sides of an object


@dataclass(frozen=True)
class AxisDirection:
    """
    One of the two directions along an axis of a body's own frame.
    """

    axis: int
    """
    The axis: 0 for x, 1 for y, 2 for z.
    """

    sign: int
    """
    1 along the axis, -1 against it.
    """

    @property
    def normal(self) -> NDArray[numpy.float64]:
        """
        :return: The direction as a unit vector in the body's frame.
        """
        normal = numpy.zeros(3)
        normal[self.axis] = self.sign
        return normal


class ObjectSide(AxisDirection, Enum):
    """
    A side of an object, named in the object's own frame: its front faces along its x
    axis, its left along its y axis and its top along its z axis.
    """

    FRONT = 0, 1
    BACK = 0, -1
    LEFT = 1, 1
    RIGHT = 1, -1
    TOP = 2, 1
    BOTTOM = 2, -1
