extern crate alloc;

#[path = "../../../src/hda/playback.rs"]
mod playback;

use playback::*;

#[test]
fn virtualbox_front_and_raven_match() {
    assert_eq!(first_output(0x4401, 0x2668_8086), Some((0x100, 1)));
    assert_eq!(first_output(0x4401, RAVEN), Some((0x100, 5)));
    assert_eq!(first_output(0x1101, 0x293e_8086), Some((0xa0, 1)));
    assert_eq!(first_output(0x0401, RAVEN), None);
}

#[test]
fn no_out_of_range_descriptors_or_tags() {
    for gcap in 0..=u16::MAX {
        if let Some((offset, tag)) = first_output(gcap, RAVEN) {
            assert!(gcap >> 12 > 0);
            assert_eq!((offset - 0x80) / 32, ((gcap >> 8) & 15) as usize);
            assert!((1..=15).contains(&tag));
        } else {
            assert_eq!(gcap >> 12, 0);
        }
    }
}

#[test]
fn msi_pins_and_sku() {
    assert_eq!(ALC256, 0x10ec0256);
    assert_eq!(output_priority(0x90170110, 0x40058d), Some(0));
    assert_eq!(output_priority(0x02211020, 0x40058d), Some(1));
    assert_eq!(output_priority(0x90170110, 0x40078d), None);
    assert_eq!(output_priority(0x40493b6d, 0), None);
    assert_eq!(output_priority(0x02a19030, 0), None);
    assert_eq!(amp_gpio(0x146213ab, 0x13ab, 0x40493b6d), 0);
    assert_eq!(amp_gpio(0x14620009, 0x13ab, 0), 1);
    assert_eq!(amp_gpio(0x14620009, 0x0009, 0x40000009), 0);
}

#[test]
fn amp_gain_uses_zero_db_offset() {
    assert_eq!(unity_gain(0x80005757), 0x57);
    assert_eq!(unity_gain(0x80007f34), 0x34);
    assert_eq!(unity_gain(0x80000000), 0);
}

#[derive(Default)]
struct Mock {
    events: std::cell::RefCell<Vec<(u8, u16)>>,
}
impl Converter for Mock {
    fn stream_id(&mut self, nid: u8, val: u8) -> Result<(), ()> {
        self.events.borrow_mut().push((nid, val as u16));
        Ok(())
    }
    fn settle(&self) {
        self.events.borrow_mut().push((0, 0));
    }
    fn format(&mut self, nid: u8, val: u16) -> Result<(), ()> {
        self.events.borrow_mut().push((nid, val));
        Ok(())
    }
}
#[test]
fn msi_routes_and_rebind_after_probe() {
    let paths = select_routes(vec![
        (1, 0x21, vec![0x21, 2]),
        (0, 0x14, vec![0x14, 2]),
        (1, 0x21, vec![0x21, 3]),
    ]);
    assert_eq!(paths, [(0, 0x14, vec![0x14, 2]), (1, 0x21, vec![0x21, 3])]);
    let mut mock = Mock::default();
    for _ in 0..2 {
        bind_converters(&mut mock, &paths, 5).unwrap();
    }
    assert_eq!(
        mock.events.take(),
        [(2, 0x50), (0, 0), (2, 0x11), (3, 0x50), (0, 0), (3, 0x11)].repeat(2)
    );
}

#[test]
fn shared_dac_only_once() {
    let paths = select_routes(vec![(0, 0x14, vec![0x14, 2]), (1, 0x21, vec![0x21, 2])]);
    let mut mock = Mock::default();
    bind_converters(&mut mock, &paths, 1).unwrap();
    assert_eq!(mock.events.take(), [(2, 0x10), (0, 0), (2, 0x11)]);
    assert!(bind_converters(&mut mock, &paths, 0).is_err());
    assert!(bind_converters(&mut mock, &[], 1).is_err());
}
