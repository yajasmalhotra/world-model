"""Lightweight causal direction and point forecasts from camera-aligned observations."""

import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def lift(pixels, intrinsic, rotations):
    homogeneous = np.c_[pixels, np.ones(len(pixels))]
    rays = homogeneous @ np.linalg.inv(intrinsic).T
    return unit(np.einsum("tij,tj->ti", rotations, rays))


def tangent_velocity(rays, times):
    origin = rays[-1]
    cos = (rays @ origin).clip(-1., 1.)
    tangent = unit(rays - cos[:, None] * origin) * np.arccos(cos)[:, None]
    t = times - times.mean()
    return t @ tangent / (t @ t)


def extrapolate(origin, velocity, steps, tau):
    travel = steps if np.isinf(tau) else -tau * np.expm1(-steps / tau)
    speed = np.linalg.norm(velocity)
    angles = speed * travel
    direction = velocity / max(speed, 1e-12)
    return unit(np.cos(angles)[:, None] * origin + np.sin(angles)[:, None] * direction)


def project(rays, intrinsic, rotations):
    cam = np.einsum("tji,tj->ti", rotations, rays)
    px = cam @ intrinsic.T
    coords = px[:, :2] / np.maximum(px[:, 2:3], 1e-9)
    return coords, cam[:, 2] > 0


def triangulated_hold(rays, cameras, future_cameras):
    """Return a stationary 3D point forecast, or a direction hold if underconstrained."""
    fallback = np.broadcast_to(rays[-1], (len(future_cameras), 3))
    projectors = np.eye(3)[None] - rays[..., :, None] * rays[..., None, :]
    matrix = projectors.reshape(-1, 3)
    target = np.einsum("tij,tj->ti", projectors, cameras).reshape(-1)
    anchor, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=None)
    if rank < 3 or singular[-1] < .01 * singular[0]:
        return fallback
    offsets = anchor - cameras
    if np.mean(np.sum(offsets * rays, axis=1) > 0) < .9:
        return fallback
    residual = np.degrees(np.arccos(np.sum(unit(offsets) * rays, axis=1).clip(-1., 1.)))
    if np.median(residual) > 6:
        return fallback
    offset = anchor - future_cameras
    prediction = unit(offset)
    near_center = np.linalg.norm(offset, axis=1) < 1e-6
    return np.where(near_center[:, None], fallback, prediction)
