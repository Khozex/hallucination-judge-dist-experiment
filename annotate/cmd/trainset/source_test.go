package main

import (
	"fmt"
	"testing"

	"hallucination-judges/annotate/internal/annotation"
)

func vote(teacher string, hallucinated bool) annotation.Judgment {
	return annotation.Judgment{Rationale: teacher, IsHallucinated: hallucinated}
}

func TestMajorityFollowsTwoOfThree(t *testing.T) {
	for mask := range 8 {
		votes := [3]annotation.Judgment{
			vote("a", mask&1 != 0), vote("b", mask&2 != 0), vote("c", mask&4 != 0),
		}
		positives := mask&1 + mask>>1&1 + mask>>2&1
		want := positives >= 2

		for id := range 50 {
			if got := majority(fmt.Sprint(id), votes); got.IsHallucinated != want {
				t.Fatalf("votes %03b, id %d: got %v, want %v", mask, id, got.IsHallucinated, want)
			}
		}
	}
}

func TestMajorityUsesOnlyAgreeingTeachers(t *testing.T) {
	votes := [3]annotation.Judgment{vote("a", true), vote("b", false), vote("c", true)}
	chosen := map[string]int{}
	for id := range 200 {
		chosen[majority(fmt.Sprint(id), votes).Rationale]++
	}
	if chosen["b"] != 0 || chosen["a"] == 0 || chosen["c"] == 0 {
		t.Fatalf("unexpected choices: %v", chosen)
	}
}
