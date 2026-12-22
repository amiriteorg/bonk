//! Handbook priors. Values are typical ranges for household items (density
//! of the solid material, Coulomb friction against wood/laminate, restitution
//! for a drop onto a hard floor). σ is deliberately generous: these are
//! priors, not measurements. Sources: standard engineering tables
//! (Engineering Toolbox, MatWeb class averages); see docs/BENCH.md for how
//! they score against the fixture's ground truth.

use bonk_scene::{Estimate, MaterialSource, PhysicalMaterial};

struct Row {
    name: &'static str,
    density: (f32, f32),
    friction: (f32, f32),
    restitution: (f32, f32),
    youngs_gpa: (f32, f32),
    poisson: (f32, f32),
}

const TABLE: &[Row] = &[
    Row {
        name: "ceramic",
        density: (2400.0, 200.0),
        friction: (0.5, 0.1),
        restitution: (0.35, 0.1),
        youngs_gpa: (70.0, 20.0),
        poisson: (0.22, 0.03),
    },
    Row {
        name: "wood",
        density: (650.0, 150.0),
        friction: (0.45, 0.1),
        restitution: (0.45, 0.1),
        youngs_gpa: (11.0, 3.0),
        poisson: (0.35, 0.05),
    },
    Row {
        name: "plastic",
        density: (1050.0, 80.0),
        friction: (0.4, 0.1),
        restitution: (0.55, 0.1),
        youngs_gpa: (2.3, 0.5),
        poisson: (0.35, 0.03),
    },
    Row {
        name: "glass",
        density: (2500.0, 60.0),
        friction: (0.4, 0.1),
        restitution: (0.6, 0.1),
        youngs_gpa: (70.0, 5.0),
        poisson: (0.22, 0.02),
    },
    Row {
        name: "steel",
        density: (7850.0, 60.0),
        friction: (0.5, 0.1),
        restitution: (0.6, 0.1),
        youngs_gpa: (200.0, 10.0),
        poisson: (0.29, 0.01),
    },
    Row {
        name: "aluminium",
        density: (2700.0, 30.0),
        friction: (0.45, 0.1),
        restitution: (0.55, 0.1),
        youngs_gpa: (69.0, 3.0),
        poisson: (0.33, 0.01),
    },
    Row {
        name: "paper",
        density: (800.0, 150.0),
        friction: (0.5, 0.1),
        restitution: (0.2, 0.1),
        youngs_gpa: (3.0, 1.0),
        poisson: (0.3, 0.05),
    },
    Row {
        name: "cardboard",
        density: (150.0, 80.0),
        friction: (0.5, 0.1),
        restitution: (0.2, 0.1),
        youngs_gpa: (1.0, 0.5),
        poisson: (0.3, 0.05),
    },
    Row {
        name: "rubber",
        density: (1100.0, 100.0),
        friction: (0.9, 0.2),
        restitution: (0.75, 0.1),
        youngs_gpa: (0.01, 0.005),
        poisson: (0.49, 0.005),
    },
    Row {
        name: "foam",
        density: (50.0, 30.0),
        friction: (0.6, 0.2),
        restitution: (0.2, 0.1),
        youngs_gpa: (0.001, 0.0005),
        poisson: (0.3, 0.1),
    },
    Row {
        name: "fabric",
        density: (350.0, 150.0),
        friction: (0.8, 0.15),
        restitution: (0.05, 0.05),
        youngs_gpa: (0.005, 0.004),
        poisson: (0.3, 0.1),
    },
    // A heap of cloth, or a bag with things in it: one body, not a sheet.
    Row {
        name: "textile",
        density: (200.0, 100.0),
        friction: (0.7, 0.15),
        restitution: (0.05, 0.05),
        youngs_gpa: (0.001, 0.0005),
        poisson: (0.3, 0.1),
    },
    Row {
        name: "stone",
        density: (2400.0, 250.0),
        friction: (0.55, 0.1),
        restitution: (0.3, 0.1),
        youngs_gpa: (30.0, 10.0),
        poisson: (0.2, 0.05),
    },
];

fn to_material(r: &Row) -> PhysicalMaterial {
    PhysicalMaterial {
        name: r.name.into(),
        density: Estimate::new(r.density.0, r.density.1),
        friction: Estimate::new(r.friction.0, r.friction.1),
        restitution: Estimate::new(r.restitution.0, r.restitution.1),
        youngs_modulus: Some(Estimate::new(r.youngs_gpa.0 * 1e9, r.youngs_gpa.1 * 1e9)),
        poisson_ratio: Some(Estimate::new(r.poisson.0, r.poisson.1)),
        source: MaterialSource::Prior {
            category: r.name.into(),
        },
    }
}

/// Look up a material by name (case-insensitive). "unknown" is the wide prior.
pub fn material(name: &str) -> Option<PhysicalMaterial> {
    let n = name.trim().to_ascii_lowercase();
    if n == "unknown" {
        return Some(unknown());
    }
    TABLE.iter().find(|r| r.name == n).map(to_material)
}

pub fn material_names() -> impl Iterator<Item = &'static str> {
    TABLE.iter().map(|r| r.name)
}

/// The honest "we don't know" material: wide uncertainty on everything.
pub fn unknown() -> PhysicalMaterial {
    PhysicalMaterial {
        name: "unknown".into(),
        density: Estimate::new(800.0, 600.0),
        friction: Estimate::new(0.5, 0.2),
        restitution: Estimate::new(0.3, 0.2),
        youngs_modulus: None,
        poisson_ratio: None,
        source: MaterialSource::Prior {
            category: "unknown".into(),
        },
    }
}

/// What we believe about a kind of object before measuring it.
#[derive(Debug, Clone, Copy)]
pub struct Category {
    pub label: &'static str,
    pub material: &'static str,
    /// Typical mass (kg).
    pub mass: Estimate,
    /// Fraction of the object's envelope volume that is solid material.
    pub solidity: Estimate,
}

const CATEGORIES: &[Category] = &[
    Category {
        label: "mug",
        material: "ceramic",
        mass: Estimate::new(0.33, 0.08),
        solidity: Estimate::new(0.22, 0.06),
    },
    Category {
        label: "cup",
        material: "ceramic",
        mass: Estimate::new(0.25, 0.08),
        solidity: Estimate::new(0.2, 0.06),
    },
    Category {
        label: "bottle",
        material: "glass",
        mass: Estimate::new(0.5, 0.3),
        solidity: Estimate::new(0.15, 0.08),
    },
    Category {
        label: "keyboard",
        material: "plastic",
        mass: Estimate::new(0.7, 0.25),
        solidity: Estimate::new(0.3, 0.1),
    },
    Category {
        label: "mouse",
        material: "plastic",
        mass: Estimate::new(0.1, 0.03),
        solidity: Estimate::new(0.35, 0.1),
    },
    Category {
        label: "books",
        material: "paper",
        mass: Estimate::new(1.0, 0.5),
        solidity: Estimate::new(0.75, 0.1),
    },
    Category {
        label: "book",
        material: "paper",
        mass: Estimate::new(0.5, 0.25),
        solidity: Estimate::new(0.75, 0.1),
    },
    Category {
        label: "laptop",
        material: "aluminium",
        mass: Estimate::new(1.6, 0.4),
        solidity: Estimate::new(0.35, 0.1),
    },
    Category {
        label: "phone",
        material: "glass",
        mass: Estimate::new(0.19, 0.03),
        solidity: Estimate::new(0.8, 0.1),
    },
    Category {
        label: "monitor",
        material: "plastic",
        mass: Estimate::new(5.0, 2.0),
        solidity: Estimate::new(0.1, 0.05),
    },
    Category {
        label: "door",
        material: "wood",
        mass: Estimate::new(4.0, 2.0),
        solidity: Estimate::new(1.0, 0.2),
    },
    Category {
        label: "drawer",
        material: "wood",
        mass: Estimate::new(3.0, 1.5),
        solidity: Estimate::new(0.3, 0.1),
    },
    Category {
        label: "desk",
        material: "wood",
        mass: Estimate::new(30.0, 12.0),
        solidity: Estimate::new(0.5, 0.2),
    },
];

/// Categories `segment`, phone classifiers and photo labels produce for
/// loose clutter.
const CLUTTER: &[Category] = &[
    Category {
        label: "clothes",
        material: "textile",
        mass: Estimate::new(1.0, 0.8),
        solidity: Estimate::new(0.5, 0.2),
    },
    Category {
        label: "bag",
        material: "textile",
        mass: Estimate::new(3.0, 2.5),
        solidity: Estimate::new(0.4, 0.2),
    },
    Category {
        label: "pillow",
        material: "textile",
        mass: Estimate::new(0.6, 0.3),
        solidity: Estimate::new(0.3, 0.1),
    },
    Category {
        label: "box",
        material: "cardboard",
        mass: Estimate::new(1.0, 1.0),
        solidity: Estimate::new(0.3, 0.2),
    },
    Category {
        label: "basket",
        material: "wood",
        mass: Estimate::new(0.6, 0.4),
        solidity: Estimate::new(0.1, 0.05),
    },
    Category {
        label: "dish",
        material: "ceramic",
        mass: Estimate::new(0.4, 0.25),
        solidity: Estimate::new(0.2, 0.08),
    },
    Category {
        label: "vase",
        material: "ceramic",
        mass: Estimate::new(0.8, 0.5),
        solidity: Estimate::new(0.2, 0.08),
    },
    Category {
        label: "lamp",
        material: "plastic",
        mass: Estimate::new(1.0, 0.7),
        solidity: Estimate::new(0.1, 0.06),
    },
    Category {
        label: "plant",
        material: "textile",
        mass: Estimate::new(2.0, 1.8),
        solidity: Estimate::new(0.2, 0.1),
    },
    Category {
        label: "remote",
        material: "plastic",
        mass: Estimate::new(0.12, 0.05),
        solidity: Estimate::new(0.6, 0.15),
    },
    Category {
        label: "toy",
        material: "plastic",
        mass: Estimate::new(0.3, 0.3),
        solidity: Estimate::new(0.3, 0.15),
    },
    Category {
        label: "fabric",
        material: "fabric",
        mass: Estimate::new(0.1, 0.08),
        solidity: Estimate::new(0.3, 0.15),
    },
    Category {
        label: "sock",
        material: "fabric",
        mass: Estimate::new(0.04, 0.02),
        solidity: Estimate::new(0.35, 0.15),
    },
    Category {
        label: "towel",
        material: "fabric",
        mass: Estimate::new(0.3, 0.2),
        solidity: Estimate::new(0.3, 0.15),
    },
    Category {
        label: "shirt",
        material: "fabric",
        mass: Estimate::new(0.18, 0.08),
        solidity: Estimate::new(0.25, 0.15),
    },
    Category {
        label: "ball",
        material: "rubber",
        mass: Estimate::new(0.3, 0.25),
        solidity: Estimate::new(0.12, 0.08),
    },
    Category {
        label: "shoe",
        material: "rubber",
        mass: Estimate::new(0.35, 0.15),
        solidity: Estimate::new(0.3, 0.1),
    },
    Category {
        label: "object",
        material: "unknown",
        mass: Estimate::new(0.5, 1.0),
        solidity: Estimate::new(0.5, 0.3),
    },
];

const UNKNOWN_CATEGORY: Category = Category {
    label: "unknown",
    material: "unknown",
    mass: Estimate::new(1.0, 2.0),
    solidity: Estimate::new(0.5, 0.3),
};

/// Category for an object label (exact match, case-insensitive), or the unknown category.
pub fn category(label: &str) -> Category {
    let l = label.trim().to_ascii_lowercase();
    CATEGORIES
        .iter()
        .chain(CLUTTER)
        .copied()
        .find(|c| c.label == l)
        .unwrap_or(UNKNOWN_CATEGORY)
}

/// Materials simulated as deformable cloth rather than rigid bodies.
pub fn is_soft(material: &str) -> bool {
    matches!(material.trim().to_ascii_lowercase().as_str(), "fabric")
}

/// Map an image-classifier label (Apple Vision `VNClassifyImageRequest`
/// identifiers, or any lower-case English noun) to one of our categories.
/// Matching is by keyword because classifier taxonomies differ; returns
/// `None` when nothing physical is implied (e.g. "indoor", "wood_floor").
pub fn category_for_label(identifier: &str) -> Option<&'static str> {
    let l = identifier
        .trim()
        .to_ascii_lowercase()
        .replace([' ', '-'], "_");
    const MAP: &[(&[&str], &str)] = &[
        (&["sock", "hosiery"], "sock"),
        (&["towel", "blanket", "rag", "cloth_napkin"], "towel"),
        (
            &[
                "shirt", "sweater", "hoodie", "jeans", "pants", "trousers", "dress", "clothing",
                "apparel", "garment", "textile", "fabric", "scarf",
            ],
            "shirt",
        ),
        (
            &["shoe", "sneaker", "footwear", "boot", "sandal", "slipper"],
            "shoe",
        ),
        (&["ball"], "ball"),
        (&["mug", "cup", "teacup"], "mug"),
        (&["book", "notebook", "magazine"], "book"),
        (&["keyboard"], "keyboard"),
        (&["mouse"], "mouse"),
        (&["laptop", "notebook_computer"], "laptop"),
        (&["phone", "smartphone"], "phone"),
        (&["bottle"], "bottle"),
        (&["monitor", "screen", "display"], "monitor"),
    ];
    MAP.iter()
        .find(|(keys, _)| keys.iter().any(|k| l.contains(k)))
        .map(|(_, c)| *c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_labels_map_to_physics() {
        assert_eq!(category_for_label("sock"), Some("sock"));
        assert_eq!(category_for_label("Athletic Shoe"), Some("shoe"));
        assert_eq!(category_for_label("soccer_ball"), Some("ball"));
        assert_eq!(category_for_label("coffee_mug"), Some("mug"));
        assert_eq!(category_for_label("computer_keyboard"), Some("keyboard"));
        assert_eq!(category_for_label("indoor"), None);
        // Fabric categories are simulated as cloth.
        for c in ["sock", "towel", "shirt"] {
            assert!(is_soft(category(c).material), "{c}");
        }
        assert!(!is_soft(category("shoe").material));
    }
}
