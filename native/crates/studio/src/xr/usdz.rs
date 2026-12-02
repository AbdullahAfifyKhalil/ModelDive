//! The current scene as USDZ, for headsets whose browser has no live passthrough mode
//! (Vision Pro Safari: AR Quick Look puts it in the room; iPhone and iPad too). A still copy:
//! the page fetches it again for a newer one. Spheres and boxes with one UsdPreviewSurface
//! material per colour; edges as thin cylinders (Quick Look has no lines; arcs are drawn straight),
//! at most `MAX_EDGES`.

use super::scene::Scene;

/// Nodes kept (Quick Look stays smooth with a few hundred prims).
pub const MAX_NODES: usize = 800;
pub const MAX_EDGES: usize = 600;

pub fn usda(scene: &Scene) -> String {
    let mut s = String::from("#usda 1.0\n(\n    defaultPrim = \"Scene\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n)\n\ndef Xform \"Scene\"\n{\n");
    let mut colors: Vec<[u8; 3]> = Vec::new();
    let quant = |c: [u8; 3]| c.map(|v| (v / 32) * 32 + 16);
    let nodes: Vec<_> = scene.nodes.iter().take(MAX_NODES).collect();
    for c in nodes.iter().map(|n| n.color).chain(scene.edges.iter().take(MAX_EDGES).map(|e| e.color)) {
        let c = quant(c);
        if !colors.contains(&c) {
            colors.push(c);
        }
    }
    s.push_str("    def Scope \"Materials\"\n    {\n");
    for (i, c) in colors.iter().enumerate() {
        let f = |v: u8| v as f32 / 255.0;
        s.push_str(&format!(
            "        def Material \"m{i}\"\n        {{\n            token outputs:surface.connect = </Scene/Materials/m{i}/S.outputs:surface>\n            def Shader \"S\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                color3f inputs:diffuseColor = ({:.3}, {:.3}, {:.3})\n                color3f inputs:emissiveColor = ({:.3}, {:.3}, {:.3})\n                float inputs:roughness = 0.6\n                token outputs:surface\n            }}\n        }}\n",
            f(c[0]), f(c[1]), f(c[2]), f(c[0]) * 0.25, f(c[1]) * 0.25, f(c[2]) * 0.25
        ));
    }
    s.push_str("    }\n");
    for (i, n) in nodes.iter().enumerate() {
        let m = colors.iter().position(|c| *c == quant(n.color)).unwrap_or(0);
        let [x, y, z] = n.p;
        match n.box_size {
            Some([hx, hy, hz]) => s.push_str(&format!(
                "    def Cube \"n{i}\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {{\n        double size = 2\n        rel material:binding = </Scene/Materials/m{m}>\n        double3 xformOp:translate = ({x:.4}, {y:.4}, {z:.4})\n        float3 xformOp:scale = ({hx:.4}, {hy:.4}, {hz:.4})\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"]\n    }}\n"
            )),
            None => s.push_str(&format!(
                "    def Sphere \"n{i}\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {{\n        double radius = {:.4}\n        rel material:binding = </Scene/Materials/m{m}>\n        double3 xformOp:translate = ({x:.4}, {y:.4}, {z:.4})\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }}\n",
                n.size.max(0.002)
            )),
        }
    }
    // Edges: a cylinder along y, turned onto the edge (quaternion from +y to the direction).
    let at: std::collections::HashMap<&str, [f32; 3]> = nodes.iter().map(|n| (n.id.as_str(), n.p)).collect();
    let mut k = 0;
    for e in &scene.edges {
        if k >= MAX_EDGES {
            break;
        }
        let (Some(a), Some(b)) = (at.get(e.a.as_str()), at.get(e.b.as_str())) else { continue };
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l < 1e-4 {
            continue;
        }
        let u = [d[0] / l, d[1] / l, d[2] / l];
        // q = rotation taking (0,1,0) to u: axis (0,1,0) × u = (u.z, 0, -u.x), angle acos(u.y).
        let (w, x, z) = if u[1] < -0.9999 { (0.0, 1.0, 0.0) } else { let w = ((1.0 + u[1]) * 0.5).sqrt(); (w, u[2] / (2.0 * w), -u[0] / (2.0 * w)) };
        let m = colors.iter().position(|c| *c == quant(e.color)).unwrap_or(0);
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
        let r = 0.0012 + 0.002 * e.w.clamp(0.0, 1.0);
        s.push_str(&format!(
            "    def Cylinder \"e{k}\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {{\n        uniform token axis = \"Y\"\n        double height = {l:.4}\n        double radius = {r:.4}\n        rel material:binding = </Scene/Materials/m{m}>\n        double3 xformOp:translate = ({:.4}, {:.4}, {:.4})\n        quatf xformOp:orient = ({w:.5}, {x:.5}, 0, {z:.5})\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]\n    }}\n",
            mid[0], mid[1], mid[2]
        ));
        k += 1;
    }
    s.push_str("}\n");
    s
}

/// A USDZ package: an uncompressed zip whose file data starts on 64-byte boundaries.
pub fn usdz(scene: &Scene) -> Vec<u8> {
    package(&[("scene.usda", usda(scene).into_bytes())])
}

pub fn package(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in files {
        let crc = modeldive_core::readers::zip::crc32(data);
        let offset = out.len() as u32;
        let header_len = 30 + name.len();
        let pad = (64 - (out.len() + header_len + 4) % 64) % 64;
        let extra_len = 4 + pad;
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0]); // version, flags, stored, time, date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(extra_len as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        // A padding extra field (id 0x1986, as Apple's tools write).
        out.extend_from_slice(&0x1986u16.to_le_bytes());
        out.extend_from_slice(&(pad as u16).to_le_bytes());
        out.extend(std::iter::repeat_n(0u8, pad));
        debug_assert_eq!(out.len() % 64, 0);
        out.extend_from_slice(data);
        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0]);
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x06054b50u32.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_package_reads_back() {
        let s = crate::xr::scene::layer_tower("A", "t", 3, Some(1), 3);
        let z = usdz(&s);
        let text = usda(&s);
        assert!(text.contains("def Cube") && text.contains("def Sphere") && text.contains("UsdPreviewSurface"));
        assert!(text.contains("def Cylinder") && text.contains("xformOp:orient"), "edges are drawn");
        // The data starts on a 64-byte boundary and is the usda text.
        let name_len = u16::from_le_bytes([z[26], z[27]]) as usize;
        let extra = u16::from_le_bytes([z[28], z[29]]) as usize;
        let start = 30 + name_len + extra;
        assert_eq!(start % 64, 0);
        assert_eq!(&z[start..start + 9], b"#usda 1.0");
        // Our own zip reader opens it.
        let dir = std::env::temp_dir().join(format!("md-usdz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s.usdz");
        std::fs::write(&p, &z).unwrap();
        let blob = modeldive_core::blob::Blob::open(&p).unwrap();
        let zip = modeldive_core::readers::zip::Zip::open(&blob).unwrap();
        assert_eq!(zip.entries.len(), 1);
        assert_eq!(zip.entries[0].method, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
