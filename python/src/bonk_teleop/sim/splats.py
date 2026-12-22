"""Draws a scan's Gaussian splats into MuJoCo's own picture, so that the robot hides the room
and the room hides the robot (the idea of SplatSim, Qureshi et al., 2024).

MuJoCo draws first. Then, in the same OpenGL frame and against the same depth, each splat becomes
the ellipse it covers (Kerbl et al., 2023), blended far to near. What the robot keeps the light
from is darker: that is how you see how far above a scanned desk the gripper is.
"""

from __future__ import annotations

import ctypes

import mujoco
import numpy as np

VERTEX = """#version 120
attribute vec3 at, spread_a, spread_b;  // spread is the covariance: xx xy xz, yy yz zz
attribute vec4 colour;
attribute vec3 corner;  // the third is 1 for what the robot can carry about
uniform mat4 view, light, carried;
uniform vec4 lens;    // focal length x, y and centre x, y, in pixels
uniform vec4 lamp;    // its focal length, near, far, and how dark its shadows are
uniform vec2 size, range;
uniform float half_range;
uniform sampler2D shade;
varying vec4 rgba;
varying vec2 local;

float lit(vec2 where, float z, float slack) {
  if (clamp(where, 0.0, 1.0) != where) return 1.0;
  float d = texture2DLod(shade, where, 0.0).r;
  return z > lamp.y * lamp.z / (d * (lamp.z - lamp.y) + lamp.y) + slack ? 0.0 : 1.0;
}
void main() {
  mat4 place = corner.z > 0.5 ? carried : mat4(1.0);
  vec4 at_ = place * vec4(at, 1.0);
  vec3 p = (view * at_).xyz;
  float z = -p.z;
  if (z < 0.03) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); rgba = vec4(0.0); local = vec2(9.0); return; }
  mat3 turn = mat3(view) * mat3(place);
  mat3 c = turn * mat3(spread_a, vec3(spread_a.y, spread_b.xy), vec3(spread_a.z, spread_b.yz)) * transpose(turn);
  vec3 u = vec3(lens.x / z, 0.0, lens.x * p.x / (z * z)), v = vec3(0.0, lens.y / z, lens.y * p.y / (z * z));
  float a = dot(u, c * u) + 0.25, b = dot(u, c * v), d = dot(v, c * v) + 0.25;
  float middle = 0.5 * (a + d), out_ = sqrt(max(0.25 * (a - d) * (a - d) + b * b, 0.0));
  vec2 way = abs(b) > 1e-5 ? normalize(vec2(b, middle + out_ - a)) : (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 half_ = 3.0 * sqrt(vec2(middle + out_, max(middle - out_, 0.1)));
  vec2 pixel = vec2(lens.x * p.x, lens.y * p.y) / z + lens.zw;
  pixel += corner.x * half_.x * way + corner.y * half_.y * vec2(-way.y, way.x);
  local = 3.0 * corner.xy;

  vec3 q = (light * at_).xyz;
  float bright = 1.0;
  if (lamp.w > 0.0 && q.z < 0.0) {
    vec2 where = 0.5 - 0.5 * lamp.x * q.xy / q.z;
    vec2 e = vec2(0.006, 0.0);
    float k = corner.z > 0.5 ? 0.05 : 0.008;  // it does not throw a shadow on itself
    bright = 0.2 * (lit(where, -q.z, k) + lit(where + e.xy, -q.z, k) + lit(where - e.xy, -q.z, k) + lit(where + e.yx, -q.z, k) + lit(where - e.yx, -q.z, k));
  }
  rgba = vec4(colour.rgb * mix(1.0 - lamp.w, 1.0, bright), colour.a);

  float near = range.x, far = range.y;
  float depth = -((far + near) * z - 2.0 * far * near) / (far - near);  // reversed, like MuJoCo's
  if (half_range > 0.5) depth = 0.5 * (depth + z);
  gl_Position = vec4((2.0 * pixel / size - 1.0) * z, depth, z);
}
"""
FRAGMENT = """#version 120
varying vec4 rgba;
varying vec2 local;
void main() {
  float q = dot(local, local);
  if (q > 9.0) discard;
  gl_FragColor = vec4(rgba.rgb, rgba.a * exp(-0.5 * q));
}
"""
CLIP_DEPTH_MODE, ZERO_TO_ONE, LUMINANCE32F = 0x935D, 0x935F, 0x8818
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
NEAR, FAR, DARK = 0.3, 6.0, 0.45  # what the light sees, in metres, and how dark its shadows are


def _pose(eye: np.ndarray, ahead: np.ndarray, up: np.ndarray) -> np.ndarray:
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = np.cross(ahead, up), up, -ahead
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def _corners(which: np.ndarray) -> np.ndarray:
    return which.astype(np.uint32)[:, None] * 4 + np.arange(4, dtype=np.uint32)


class Splats:
    """Splats in the scene's frame, with one set of buffers for each renderer that draws them."""

    def __init__(self, pos: np.ndarray, spread: np.ndarray, rgba: np.ndarray, work: tuple[np.ndarray, float], fixed: int | None = None):
        """The first `fixed` stay put, and the rest go where `carry` says (default: all stay). `spread`
        is each one's 3x3 covariance. `work` is the middle and the radius of what the robot can throw
        a shadow on."""
        self.work = work
        self.pos = pos.astype(np.float32)
        one = np.zeros(len(pos), [("at", "<f4", 3), ("a", "<f4", 3), ("b", "<f4", 3), ("rgba", "u1", 4), ("corner", "<f4", 3)])
        one["at"] = pos
        one["a"], one["b"] = spread[:, 0], spread[:, [1, 1, 2], [1, 2, 2]]
        one["rgba"] = np.clip(rgba * 255 + 0.5, 0, 255)
        self.data = np.repeat(one, 4)
        self.data["corner"][:, :2] = np.tile(CORNERS, (len(pos), 1))
        self.fixed = len(pos) if fixed is None else fixed
        self.data["corner"][4 * self.fixed :, 2] = 1
        self._carried = np.eye(4, dtype=np.float32)
        self._ready: dict[int, tuple] = {}
        self._orders: list[tuple] = []  # the last few: camera, lens, how far it may move, order
        self._shade: tuple[float, np.ndarray, np.ndarray, float] | None = None  # when, depths, the light's pose and focal length
        self._lamp: mujoco.Renderer | None = None

    def __len__(self) -> int:
        return len(self.pos)

    def carry(self, rot: np.ndarray, pos: np.ndarray) -> None:
        """Where the ones that do not stay put are now."""
        self._carried[:3, :3], self._carried[:3, 3] = rot, pos

    def render(self, renderer: mujoco.Renderer, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        """What `renderer.render()` would return, with the splats in it."""
        if self._shade is None or abs(self._shade[0] - data.time) > 0.05:  # every other picture
            self._look_from_light(model, data)
        out = np.empty((renderer.height, renderer.width, 3), np.uint8)
        self._mujoco(renderer)
        self._draw(renderer)
        mujoco.mjr_readPixels(out, None, renderer._rect, renderer._mjr_context)
        return out[::-1].copy()

    def close(self) -> None:
        """Before or after the renderers are closed: their buffers go with them."""
        self._ready.clear()
        if self._lamp:
            self._lamp.close()
        self._lamp = self._shade = None

    @staticmethod
    def _mujoco(renderer: mujoco.Renderer) -> None:
        if renderer._gl_context:
            renderer._gl_context.make_current()
        mujoco.mjr_render(renderer._rect, renderer.scene, renderer._mjr_context)

    def _look_from_light(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """How far the light gets, which is what is not in shadow."""
        if self._lamp is None:
            self._lamp = mujoco.Renderer(model, 256, 256)
            self._lamp._mjr_context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZERONEAR
        lamp = self._lamp
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1  # the solid shape of what is drawn as splats
        lamp.update_scene(data, scene_option=option)
        lamp.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        eye = data.light_xpos[0].copy()
        away = np.linalg.norm(self.work[0] - eye)
        ahead, focal = (self.work[0] - eye) / away, away / self.work[1]
        right = np.cross(ahead, [0, 1, 0])
        up = np.cross(right / np.linalg.norm(right), ahead)
        for camera in lamp.scene.camera:
            camera.pos[:], camera.forward[:], camera.up[:] = eye, ahead, up
            camera.frustum_center, camera.frustum_near, camera.frustum_far = 0, NEAR, FAR
            camera.frustum_bottom, camera.frustum_top = -NEAR / focal, NEAR / focal
        self._mujoco(lamp)
        depth = np.empty((256, 256), np.float32)
        mujoco.mjr_readPixels(None, depth, lamp._rect, lamp._mjr_context)
        self._shade = data.time, 1 - depth, _pose(eye, ahead, up), focal

    def _order(self, view: np.ndarray, slopes: tuple[float, float]) -> np.ndarray:
        """The corners of those in view, far to near."""
        rank, corners = self._order_fixed(view, slopes)
        if self.fixed < len(self.pos):
            at = self.pos[self.fixed :] @ self._carried[:3, :3].T + self._carried[:3, 3]
            own, which = self._sort(at, view, slopes)
            corners = np.insert(corners, np.searchsorted(rank, own), _corners(which + self.fixed), axis=0)
        return corners.reshape(-1)

    def _order_fixed(self, view: np.ndarray, slopes: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """A camera that has hardly moved since it was last sorted for, given how near things are,
        can do with the same order."""
        eye = -view[:3, :3].T @ view[:3, 3]
        for old, lens, slack, order in self._orders:
            if lens == slopes and np.linalg.norm(old[:3, :3] - view[:3, :3]) < 0.05 and np.linalg.norm(eye + old[:3, :3].T @ old[:3, 3]) < slack:
                return order
        rank, seen = self._sort(self.pos[: self.fixed], view, slopes)
        nearest = 0.03 / (float(rank[-1 - len(rank) // 50]) / 65535) ** 2 if len(rank) and rank[-1 - len(rank) // 50] else 1.0
        order = rank, _corners(seen)
        self._orders = [*self._orders[-5:], (view, slopes, 0.02 * nearest, order)]
        return order

    @staticmethod
    def _sort(pos: np.ndarray, view: np.ndarray, slopes: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """Those in view, far to near, after how near each is."""
        p = pos @ view[:3, :3].T + view[:3, 3]
        z = -p[:, 2]
        wide, high = 1.15 * slopes[0] * z + 0.15, 1.15 * slopes[1] * z + 0.15  # for `slack`, and as they have a size
        seen = np.flatnonzero((z > 0.03) & (np.abs(p[:, 0]) < wide) & (np.abs(p[:, 1]) < high))
        # 16 bits, which numpy sorts in linear time, spent mostly on what is near.
        rank = (np.sqrt(0.03 / z[seen]) * 65535).astype(np.uint16)
        turn = np.argsort(rank, kind="stable")
        return rank[turn], seen[turn]

    def _draw(self, renderer: mujoco.Renderer) -> None:
        from OpenGL import GL as gl

        if id(renderer) not in self._ready:
            self._ready[id(renderer)] = self._prepare(gl)
        program, places, vertices, indices, texture = self._ready[id(renderer)]
        a, b = renderer.scene.camera
        view = _pose(*((getattr(a, k) + getattr(b, k)).astype(np.float32) / 2 for k in ("pos", "forward", "up")))
        width, height, near, far = renderer.width, renderer.height, a.frustum_near, a.frustum_far
        focal = near * height / (a.frustum_top - a.frustum_bottom)
        order = self._order(view, (width / 2 / focal, height / 2 / focal))
        _, depth, light, throw = self._shade
        try:
            half = gl.glGetIntegerv(CLIP_DEPTH_MODE) == ZERO_TO_ONE
        except gl.GLError:  # no such setting here
            half = False

        gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
        gl.glUseProgram(program)
        put = lambda name: gl.glGetUniformLocation(program, name)  # noqa: E731
        gl.glUniformMatrix4fv(put("view"), 1, gl.GL_TRUE, view)
        gl.glUniformMatrix4fv(put("light"), 1, gl.GL_TRUE, light)
        gl.glUniformMatrix4fv(put("carried"), 1, gl.GL_TRUE, self._carried)
        gl.glUniform4f(put("lens"), focal, focal, width / 2, height / 2)
        gl.glUniform4f(put("lamp"), throw, NEAR, FAR, DARK)
        gl.glUniform2f(put("size"), width, height)
        gl.glUniform2f(put("range"), near, far)
        gl.glUniform1f(put("half_range"), float(half))
        gl.glUniform1i(put("shade"), 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, LUMINANCE32F, *depth.shape, 0, gl.GL_LUMINANCE, gl.GL_FLOAT, depth)
        for switch in (gl.GL_LIGHTING, gl.GL_CULL_FACE, gl.GL_ALPHA_TEST, gl.GL_STENCIL_TEST, gl.GL_FOG):
            gl.glDisable(switch)
        for switch in (gl.GL_DEPTH_TEST, gl.GL_BLEND):
            gl.glEnable(switch)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        gl.glColorMask(True, True, True, True)
        gl.glDepthMask(False)
        gl.glDepthFunc(gl.GL_GEQUAL)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vertices)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, indices)
        gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, order.nbytes, order, gl.GL_STREAM_DRAW)
        for place, (count, kind, scaled, offset) in places:
            gl.glEnableVertexAttribArray(place)
            gl.glVertexAttribPointer(place, count, kind, scaled, self.data.itemsize, ctypes.c_void_p(offset))
        gl.glDrawElements(gl.GL_QUADS, len(order), gl.GL_UNSIGNED_INT, None)
        for place, _ in places:
            gl.glDisableVertexAttribArray(place)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, 0)
        gl.glUseProgram(0)
        gl.glPopAttrib()

    def _prepare(self, gl) -> tuple:
        program = gl.glCreateProgram()
        for kind, source in ((gl.GL_VERTEX_SHADER, VERTEX), (gl.GL_FRAGMENT_SHADER, FRAGMENT)):
            shader = gl.glCreateShader(kind)
            gl.glShaderSource(shader, source)
            gl.glCompileShader(shader)
            if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
                raise RuntimeError(f"cannot draw splats: {gl.glGetShaderInfoLog(shader)}")
            gl.glAttachShader(program, shader)
        gl.glLinkProgram(program)
        if not gl.glGetProgramiv(program, gl.GL_LINK_STATUS):
            raise RuntimeError(f"cannot draw splats: {gl.glGetProgramInfoLog(program)}")
        layout = {
            "at": (3, gl.GL_FLOAT, False, 0),
            "spread_a": (3, gl.GL_FLOAT, False, 12),
            "spread_b": (3, gl.GL_FLOAT, False, 24),
            "colour": (4, gl.GL_UNSIGNED_BYTE, True, 36),
            "corner": (3, gl.GL_FLOAT, False, 40),
        }
        places = [(gl.glGetAttribLocation(program, name), how) for name, how in layout.items()]
        vertices, indices = gl.glGenBuffers(2)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vertices)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, self.data.nbytes, self.data, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        texture = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        for what, how in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
        ):  # fmt: skip
            gl.glTexParameteri(gl.GL_TEXTURE_2D, what, how)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        return program, places, vertices, indices, texture
