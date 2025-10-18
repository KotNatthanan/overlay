use opencv::{
    core::{Mat, Point, Scalar},
    imgproc, highgui, prelude::*, Result,
};
use rand::Rng; // สำหรับสุ่มข้อมูล
use std::{thread, time::Duration, time::Instant};

/// ============================
/// STEP 4 OUTPUT: Postprocessing
/// ============================
#[derive(Debug, Clone)]
pub struct PostDetection {
    pub class_id: i32,              // 0 = Hyper, 1 = Neo
    pub score: f32,                 // ความมั่นใจ
    pub bbox: (f32, f32, f32, f32), // (x, y, w, h)
    pub track_id: i32,              // ID ของวัตถุ
}

/// ============================
/// STEP 5: OverlayPlan (Convert)
/// ============================
#[derive(Debug, Clone)]
pub struct Detection {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub class_id: i32,
    pub confidence: f32,
    pub track_id: i32,
}

/// แปลง Vec<PostDetection> → Vec<Detection>
pub fn convert_post_to_overlay(post: &[PostDetection]) -> Vec<Detection> {
    post.iter()
        .map(|p| Detection {
            x1: p.bbox.0 as i32,
            y1: p.bbox.1 as i32,
            x2: (p.bbox.0 + p.bbox.2) as i32,
            y2: (p.bbox.1 + p.bbox.3) as i32,
            class_id: p.class_id,
            confidence: p.score,
            track_id: p.track_id,
        })
        .collect()
}

/// ============================
/// STEP 6: OverlayRender (Drawing)
/// ============================

/// คืนค่าสีตาม class_id (BGRA)
fn get_color(class_id: i32) -> Scalar {
    match class_id {
        0 => Scalar::new(0.0, 255.0, 0.0, 255.0), // เขียว (Hyper)
        1 => Scalar::new(0.0, 0.0, 255.0, 255.0), // แดง (Neo)
        _ => Scalar::new(0.0, 0.0, 0.0, 0.0),     // โปร่งใส
    }
}

fn get_label(class_id: i32) -> Option<&'static str> {
    match class_id {
        0 => Some("Hyper"),
        1 => Some("Neo"),
        _ => None,
    }
}

/// ฟังก์ชันวาด Overlay BGRA (สำหรับ DeckLink)
pub fn overlay_detections(width: i32, height: i32, detections: &[Detection]) -> Result<Mat> {
    // ✅ สร้างภาพโปร่งใส 4 channel (BGRA)
    let mut overlay = Mat::zeros(height, width, opencv::core::CV_8UC4)?.to_mat()?;

    for det in detections {
        let Some(label) = get_label(det.class_id) else { continue; };
        let color = get_color(det.class_id);

        let box_w = (det.x2 - det.x1).max(1);
        let box_h = (det.y2 - det.y1).max(1);

        // วาดกรอบ (พร้อม alpha)
        imgproc::rectangle(
            &mut overlay,
            opencv::core::Rect::new(det.x1, det.y1, box_w, box_h),
            color,
            2,
            imgproc::LINE_8,
            0,
        )?;

        // วาด label
        let text = format!("{} {:.2}", label, det.confidence);
        let text_y = if det.y1 > 20 { det.y1 - 10 } else { det.y1 + 20 };
        imgproc::put_text(
            &mut overlay,
            &text,
            Point::new(det.x1, text_y),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            imgproc::LINE_AA,
            false,
        )?;
    }

    Ok(overlay)
}

/// ============================
/// จำลองข้อมูล Postprocessing
/// ============================
fn simulate_post_detections() -> Vec<PostDetection> {
    let mut rng = rand::thread_rng();
    let mut detections = Vec::new();
    let num_boxes = rng.gen_range(2..8);

    for i in 0..num_boxes {
        let class_id = rng.gen_range(0..=1);
        let score = rng.gen_range(0.6..0.99);
        let x = rng.gen_range(50.0..1700.0);
        let y = rng.gen_range(50.0..900.0);
        let w = rng.gen_range(80.0..200.0);
        let h = rng.gen_range(80.0..200.0);
        detections.push(PostDetection {
            class_id,
            score,
            bbox: (x, y, w, h),
            track_id: i,
        });
    }

    detections
}

/// ============================
/// MAIN LOOP: Overlay Real-time Simulation
/// ============================
fn main() -> Result<()> {
    let window_name = "DeepGI Overlay (BGRA, Hyper/Neo)";
    highgui::named_window(window_name, highgui::WINDOW_NORMAL)?;

    let mut last_time = Instant::now();

    loop {
        // 1️⃣ สุ่มข้อมูลใหม่
        let post_detections = simulate_post_detections();
        let detections = convert_post_to_overlay(&post_detections);

        // 2️⃣ วาด overlay (BGRA)
        let overlay = overlay_detections(1920, 1080, &detections)?;

        // 3️⃣ แสดงภาพ overlay
        highgui::imshow(window_name, &overlay)?;

        // 4️⃣ แสดง FPS
        let elapsed = last_time.elapsed().as_secs_f32();
        if elapsed > 0.0 {
            println!("FPS: {:.1}", 1.0 / elapsed);
        }
        last_time = Instant::now();

        // 5️⃣ เว้นระยะให้ ~30 FPS
        thread::sleep(Duration::from_millis(33));

        // 6️⃣ ESC เพื่อออก
        if highgui::wait_key(1)? == 27 {
            break;
        }
    }

    Ok(())
}
