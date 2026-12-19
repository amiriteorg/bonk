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

/// Look up a material by name (case-insensitive).
pub fn material(name: &str) -> Option<PhysicalMaterial> {
    let n = name.trim().to_ascii_lowercase();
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
        label: "desk",
        material: "wood",
        mass: Estimate::new(30.0, 12.0),
        solidity: Estimate::new(0.5, 0.2),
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
        .copied()
        .find(|c| c.label == l)
        .unwrap_or(UNKNOWN_CATEGORY)
}
