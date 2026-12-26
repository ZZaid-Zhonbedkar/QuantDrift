use quantdrift_core::arena::BoundedArena;

#[test]
fn arena_is_bounded_and_reuses_slots() {
    let mut arena = BoundedArena::new(1);
    let first = arena.allocate(vec![1, 2]).unwrap();
    assert!(arena.allocate(vec![3]).is_err());
    assert_eq!(arena.release(first), Some(vec![1, 2]));
    assert_eq!(arena.allocate(vec![4]).unwrap(), first);
}
