//! WebGL2 renderer: one canvas, two viewports (3D slab + 2D slice) sharing a
//! single half-float 3D texture.

use crate::math::{Basis, M4, V3};
use crate::shaders::*;
use crate::tf::LUT_SIZE;
use crate::volume::Volume;
use std::collections::HashMap;
use wasm_bindgen::JsCast;
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as GL, WebGlBuffer, WebGlFramebuffer, WebGlProgram,
    WebGlShader, WebGlTexture, WebGlUniformLocation, WebGlVertexArrayObject,
};

pub const BG: [f32; 3] = [0.043, 0.043, 0.047];
const BOX_COLOR: [f32; 4] = [0.20, 0.20, 0.21, 1.0];
const CUT_COLOR: [f32; 4] = [0.95, 0.70, 0.18, 1.0];
const AXIS_COLOR: [f32; 4] = [0.62, 0.62, 0.62, 1.0];

struct Prog {
    p: WebGlProgram,
    u: HashMap<&'static str, Option<WebGlUniformLocation>>,
}

impl Prog {
    fn new(gl: &GL, vs: &str, fs: &str) -> Result<Prog, String> {
        let compile = |kind: u32, src: &str| -> Result<WebGlShader, String> {
            let s = gl.create_shader(kind).ok_or("create_shader failed")?;
            gl.shader_source(&s, src);
            gl.compile_shader(&s);
            if gl.get_shader_parameter(&s, GL::COMPILE_STATUS).as_bool() == Some(true) {
                Ok(s)
            } else {
                Err(gl.get_shader_info_log(&s).unwrap_or_default())
            }
        };
        let v = compile(GL::VERTEX_SHADER, vs)?;
        let f = compile(GL::FRAGMENT_SHADER, fs)?;
        let p = gl.create_program().ok_or("create_program failed")?;
        gl.attach_shader(&p, &v);
        gl.attach_shader(&p, &f);
        gl.link_program(&p);
        if gl.get_program_parameter(&p, GL::LINK_STATUS).as_bool() != Some(true) {
            return Err(gl.get_program_info_log(&p).unwrap_or_default());
        }
        Ok(Prog { p, u: HashMap::new() })
    }

    fn loc(&mut self, gl: &GL, n: &'static str) -> Option<WebGlUniformLocation> {
        let p = &self.p;
        self.u.entry(n).or_insert_with(|| gl.get_uniform_location(p, n)).clone()
    }
    fn i(&mut self, gl: &GL, n: &'static str, v: i32) {
        gl.uniform1i(self.loc(gl, n).as_ref(), v);
    }
    fn f(&mut self, gl: &GL, n: &'static str, v: f32) {
        gl.uniform1f(self.loc(gl, n).as_ref(), v);
    }
    fn v2(&mut self, gl: &GL, n: &'static str, a: f32, b: f32) {
        gl.uniform2f(self.loc(gl, n).as_ref(), a, b);
    }
    fn v3(&mut self, gl: &GL, n: &'static str, v: V3) {
        gl.uniform3f(self.loc(gl, n).as_ref(), v[0], v[1], v[2]);
    }
    fn v4(&mut self, gl: &GL, n: &'static str, v: [f32; 4]) {
        gl.uniform4f(self.loc(gl, n).as_ref(), v[0], v[1], v[2], v[3]);
    }
    fn m4(&mut self, gl: &GL, n: &'static str, m: &M4) {
        gl.uniform_matrix4fv_with_f32_array(self.loc(gl, n).as_ref(), false, m);
    }
}

/// Everything one frame needs. Rects are device pixels in GL convention (x, y, w, h).
pub struct Frame<'a> {
    pub vol: Option<&'a Volume>,
    pub canvas: [i32; 2],
    pub rect3: [i32; 4],
    pub rect2: [i32; 4],
    pub basis: Basis,
    pub tan_half: f32,
    pub mvp: M4,
    pub lo: V3,
    pub hi: V3,
    pub slice_origin: V3,
    pub slice_u: V3,
    pub slice_v: V3,
    pub cap: bool,
    pub mode: i32,
    pub tf_min: f32,
    pub win_lo: f32,
    pub win_width: f32,
    pub scale: f32,
    pub step_mm: f32,
    pub slice_scale: [f32; 2],
    /// World-space line lists (xyz pairs).
    pub box_back: &'a [f32],
    pub box_front: &'a [f32],
    pub cut: &'a [f32],
    /// NDC-space line list.
    pub triad: &'a [f32],
}

pub struct Renderer {
    gl: GL,
    vol_prog: Prog,
    slice_prog: Prog,
    line_prog: Prog,
    blit_prog: Prog,
    empty_vao: WebGlVertexArrayObject,
    line_vao: WebGlVertexArrayObject,
    line_buf: WebGlBuffer,
    fbo: WebGlFramebuffer,
    fbo_tex: WebGlTexture,
    fbo_size: [i32; 2],
    vol_tex: Option<WebGlTexture>,
    grid_tex: Option<WebGlTexture>,
    tf_tex: WebGlTexture,
    half: Vec<u16>,
    slab: Vec<u16>,
    verts: Vec<f32>,
}

fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mant = x & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | (((exp as u32) << 10 | (mant >> 13)) + ((mant >> 12) & 1)) as u16
}

fn tex(gl: &GL, target: u32, filter: u32) -> Result<WebGlTexture, String> {
    let t = gl.create_texture().ok_or("create_texture failed")?;
    gl.bind_texture(target, Some(&t));
    gl.tex_parameteri(target, GL::TEXTURE_MIN_FILTER, filter as i32);
    gl.tex_parameteri(target, GL::TEXTURE_MAG_FILTER, filter as i32);
    gl.tex_parameteri(target, GL::TEXTURE_WRAP_S, GL::CLAMP_TO_EDGE as i32);
    gl.tex_parameteri(target, GL::TEXTURE_WRAP_T, GL::CLAMP_TO_EDGE as i32);
    if target == GL::TEXTURE_3D {
        gl.tex_parameteri(target, GL::TEXTURE_WRAP_R, GL::CLAMP_TO_EDGE as i32);
    }
    Ok(t)
}

impl Renderer {
    pub fn new(canvas: &HtmlCanvasElement) -> Result<Renderer, String> {
        let opts = js_sys::Object::new();
        for (k, v) in [("antialias", true), ("alpha", false), ("depth", false), ("stencil", false)] {
            let _ = js_sys::Reflect::set(&opts, &k.into(), &v.into());
        }
        let _ = js_sys::Reflect::set(&opts, &"powerPreference".into(), &"high-performance".into());
        let gl: GL = canvas
            .get_context_with_context_options("webgl2", &opts)
            .ok()
            .flatten()
            .and_then(|c| c.dyn_into().ok())
            .ok_or("WebGL2 is not available")?;
        gl.pixel_storei(GL::UNPACK_ALIGNMENT, 1);

        let empty_vao = gl.create_vertex_array().ok_or("vao")?;
        let line_vao = gl.create_vertex_array().ok_or("vao")?;
        let line_buf = gl.create_buffer().ok_or("buffer")?;
        gl.bind_vertex_array(Some(&line_vao));
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&line_buf));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_with_i32(0, 3, GL::FLOAT, false, 0, 0);
        gl.bind_vertex_array(None);

        let fbo = gl.create_framebuffer().ok_or("framebuffer")?;
        let fbo_tex = tex(&gl, GL::TEXTURE_2D, GL::LINEAR)?;
        let tf_tex = tex(&gl, GL::TEXTURE_2D, GL::LINEAR)?;

        Ok(Renderer {
            vol_prog: Prog::new(&gl, QUAD_VS, VOLUME_FS)?,
            slice_prog: Prog::new(&gl, QUAD_VS, SLICE_FS)?,
            line_prog: Prog::new(&gl, LINE_VS, LINE_FS)?,
            blit_prog: Prog::new(&gl, QUAD_VS, BLIT_FS)?,
            gl,
            empty_vao,
            line_vao,
            line_buf,
            fbo,
            fbo_tex,
            fbo_size: [0, 0],
            vol_tex: None,
            grid_tex: None,
            tf_tex,
            half: (-1024..=3071).map(|h| f32_to_f16(h as f32)).collect(),
            slab: Vec::new(),
            verts: Vec::new(),
        })
    }

    pub fn set_tf(&mut self, lut: &[u8]) -> Result<(), String> {
        let gl = &self.gl;
        gl.bind_texture(GL::TEXTURE_2D, Some(&self.tf_tex));
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
            GL::TEXTURE_2D, 0, GL::RGBA8 as i32, LUT_SIZE as i32, 1, 0, GL::RGBA, GL::UNSIGNED_BYTE, Some(lut),
        )
        .map_err(|_| "transfer function upload failed".to_string())
    }

    pub fn free_volume(&mut self) {
        self.gl.delete_texture(self.vol_tex.take().as_ref());
        self.gl.delete_texture(self.grid_tex.take().as_ref());
        self.slab = Vec::new();
    }

    pub fn alloc_volume(&mut self, vol: &Volume) -> Result<(), String> {
        self.free_volume();
        let gl = &self.gl;
        let limit = gl.get_parameter(GL::MAX_3D_TEXTURE_SIZE).ok().and_then(|v| v.as_f64()).unwrap_or(2048.0) as usize;
        if vol.dims.iter().any(|&d| d > limit) {
            return Err(format!("volume exceeds the GPU 3D texture limit ({limit})"));
        }
        let [nx, ny, nz] = vol.dims.map(|d| d as i32);
        let t = tex(gl, GL::TEXTURE_3D, GL::LINEAR)?;
        gl.tex_storage_3d(GL::TEXTURE_3D, 1, GL::R16F, nx, ny, nz);
        self.vol_tex = Some(t);
        Ok(())
    }

    fn sub_image(&mut self, src: &[i16], dims: [i32; 3], z0: i32) -> Result<(), String> {
        self.slab.clear();
        let half = &self.half;
        self.slab.extend(src.iter().map(|&s| half[(s as i32 + 1024) as usize]));
        // Safety: the view is consumed by texSubImage3D before any allocation can move it.
        let view = unsafe { js_sys::Uint16Array::view(&self.slab) };
        self.gl
            .tex_sub_image_3d_with_opt_array_buffer_view(
                GL::TEXTURE_3D, 0, 0, 0, z0, dims[0], dims[1], dims[2], GL::RED, GL::HALF_FLOAT, Some(&view),
            )
            .map_err(|_| "texture upload failed".to_string())
    }

    pub fn upload_slab(&mut self, vol: &Volume, z0: usize, n: usize) -> Result<(), String> {
        let [nx, ny, _] = vol.dims;
        self.gl.bind_texture(GL::TEXTURE_3D, self.vol_tex.as_ref());
        self.sub_image(&vol.data[z0 * nx * ny..][..n * nx * ny], [nx as i32, ny as i32, n as i32], z0 as i32)
    }

    pub fn upload_grid(&mut self, vol: &Volume) -> Result<(), String> {
        let g = vol.grid_dims.map(|d| d as i32);
        let t = tex(&self.gl, GL::TEXTURE_3D, GL::NEAREST)?;
        self.gl.tex_storage_3d(GL::TEXTURE_3D, 1, GL::R16F, g[0], g[1], g[2]);
        self.grid_tex = Some(t);
        self.sub_image(&vol.grid, g, 0)?;
        self.slab = Vec::new();
        Ok(())
    }

    fn lines(&mut self, first: &mut i32, pts: &[f32], color: [f32; 4]) {
        let n = (pts.len() / 3) as i32;
        if n > 0 {
            self.line_prog.v4(&self.gl, "uColor", color);
            self.gl.draw_arrays(GL::LINES, *first, n);
        }
        *first += n;
    }

    pub fn draw(&mut self, f: &Frame) {
        let gl = self.gl.clone();
        let ready = f.vol.is_some() && self.vol_tex.is_some() && self.grid_tex.is_some();
        let [x3, y3, w3, h3] = f.rect3;
        let [x2, y2, w2, h2] = f.rect2;

        if ready && w3 > 0 && h3 > 0 {
            let vol = f.vol.unwrap();
            let size = [((w3 as f32 * f.scale) as i32).max(1), ((h3 as f32 * f.scale) as i32).max(1)];
            if size != self.fbo_size {
                gl.bind_texture(GL::TEXTURE_2D, Some(&self.fbo_tex));
                let _ = gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                    GL::TEXTURE_2D, 0, GL::RGBA8 as i32, size[0], size[1], 0, GL::RGBA, GL::UNSIGNED_BYTE, None,
                );
                gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.fbo));
                gl.framebuffer_texture_2d(GL::FRAMEBUFFER, GL::COLOR_ATTACHMENT0, GL::TEXTURE_2D, Some(&self.fbo_tex), 0);
                self.fbo_size = size;
            }
            gl.bind_framebuffer(GL::FRAMEBUFFER, Some(&self.fbo));
            gl.viewport(0, 0, size[0], size[1]);
            gl.disable(GL::SCISSOR_TEST);
            gl.disable(GL::BLEND);
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear(GL::COLOR_BUFFER_BIT);

            gl.active_texture(GL::TEXTURE0);
            gl.bind_texture(GL::TEXTURE_3D, self.vol_tex.as_ref());
            gl.active_texture(GL::TEXTURE1);
            gl.bind_texture(GL::TEXTURE_3D, self.grid_tex.as_ref());
            gl.active_texture(GL::TEXTURE2);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.tf_tex));

            let p = &mut self.vol_prog;
            gl.use_program(Some(&p.p));
            p.i(&gl, "uVol", 0);
            p.i(&gl, "uGrid", 1);
            p.i(&gl, "uTF", 2);
            p.v3(&gl, "uEye", f.basis.eye);
            p.v3(&gl, "uRight", f.basis.right);
            p.v3(&gl, "uUp", f.basis.up);
            p.v3(&gl, "uFwd", f.basis.fwd);
            p.v2(&gl, "uTan", f.tan_half * w3 as f32 / h3 as f32, f.tan_half);
            p.v3(&gl, "uSize", vol.size());
            p.v3(&gl, "uDims", vol.dims.map(|d| d as f32));
            p.v3(&gl, "uGridDims", vol.grid_dims.map(|d| d as f32));
            p.v3(&gl, "uLo", f.lo);
            p.v3(&gl, "uHi", f.hi);
            p.f(&gl, "uStep", f.step_mm);
            p.f(&gl, "uTFMin", f.tf_min);
            p.v2(&gl, "uWin", f.win_lo, 1.0 / f.win_width);
            p.i(&gl, "uMode", f.mode);
            p.f(&gl, "uCap", if f.cap { 1.0 } else { 0.0 });
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
        }

        gl.bind_framebuffer(GL::FRAMEBUFFER, None);
        gl.disable(GL::SCISSOR_TEST);
        gl.disable(GL::BLEND);
        gl.viewport(0, 0, f.canvas[0], f.canvas[1]);
        gl.clear_color(BG[0], BG[1], BG[2], 1.0);
        gl.clear(GL::COLOR_BUFFER_BIT);
        if !ready {
            return;
        }
        gl.enable(GL::SCISSOR_TEST);

        // 3D viewport: far box edges, volume, near box edges, cut outline, axes.
        if w3 > 0 && h3 > 0 {
            gl.viewport(x3, y3, w3, h3);
            gl.scissor(x3, y3, w3, h3);

            self.verts.clear();
            for part in [f.box_back, f.box_front, f.cut, f.triad] {
                self.verts.extend_from_slice(part);
            }
            gl.bind_vertex_array(Some(&self.line_vao));
            gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.line_buf));
            // Safety: consumed by bufferData before any allocation can move it.
            let view = unsafe { js_sys::Float32Array::view(&self.verts) };
            gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &view, GL::DYNAMIC_DRAW);

            let mut first = 0;
            gl.use_program(Some(&self.line_prog.p));
            self.line_prog.m4(&gl, "uMVP", &f.mvp);
            self.lines(&mut first, f.box_back, BOX_COLOR);

            gl.enable(GL::BLEND);
            gl.blend_func(GL::ONE, GL::ONE_MINUS_SRC_ALPHA);
            gl.use_program(Some(&self.blit_prog.p));
            gl.active_texture(GL::TEXTURE0);
            gl.bind_texture(GL::TEXTURE_2D, Some(&self.fbo_tex));
            self.blit_prog.i(&gl, "uTex", 0);
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
            gl.disable(GL::BLEND);

            gl.bind_vertex_array(Some(&self.line_vao));
            gl.use_program(Some(&self.line_prog.p));
            self.lines(&mut first, f.box_front, BOX_COLOR);
            self.lines(&mut first, f.cut, CUT_COLOR);
            self.line_prog.m4(&gl, "uMVP", &crate::math::IDENTITY);
            self.lines(&mut first, f.triad, AXIS_COLOR);
        }

        // Slice viewport.
        if w2 > 0 && h2 > 0 {
            gl.viewport(x2, y2, w2, h2);
            gl.scissor(x2, y2, w2, h2);
            gl.active_texture(GL::TEXTURE0);
            gl.bind_texture(GL::TEXTURE_3D, self.vol_tex.as_ref());
            let p = &mut self.slice_prog;
            gl.use_program(Some(&p.p));
            p.i(&gl, "uVol", 0);
            p.v2(&gl, "uScale", f.slice_scale[0], f.slice_scale[1]);
            p.v3(&gl, "uOrigin", f.slice_origin);
            p.v3(&gl, "uU", f.slice_u);
            p.v3(&gl, "uV", f.slice_v);
            p.v2(&gl, "uWin", f.win_lo, 1.0 / f.win_width);
            p.v3(&gl, "uBg", BG);
            gl.bind_vertex_array(Some(&self.empty_vao));
            gl.draw_arrays(GL::TRIANGLES, 0, 3);
        }
        gl.disable(GL::SCISSOR_TEST);
        gl.bind_vertex_array(None);
    }
}
