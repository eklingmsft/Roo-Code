import { checkAutoApproval } from "../index"

describe("checkAutoApproval", () => {
	describe("codebaseSearch tool", () => {
		it("should approve codebaseSearch when alwaysAllowCodebaseSearch is true", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowCodebaseSearch: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "codebaseSearch" }),
			})

			expect(result.decision).toBe("approve")
		})

		it("should ask when alwaysAllowCodebaseSearch is false", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowCodebaseSearch: false,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "codebaseSearch" }),
			})

			expect(result.decision).toBe("ask")
		})

		it("should ask when alwaysAllowCodebaseSearch is undefined", async () => {
			const state = {
				autoApprovalEnabled: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "codebaseSearch" }),
			})

			expect(result.decision).toBe("ask")
		})

		it("should ask when autoApprovalEnabled is false even if alwaysAllowCodebaseSearch is true", async () => {
			const state = {
				autoApprovalEnabled: false,
				alwaysAllowCodebaseSearch: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "codebaseSearch" }),
			})

			expect(result.decision).toBe("ask")
		})
	})

	describe("updateTodoList tool", () => {
		it("should approve updateTodoList when alwaysAllowUpdateTodoList is true", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowUpdateTodoList: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "updateTodoList" }),
			})

			expect(result.decision).toBe("approve")
		})

		it("should ask when alwaysAllowUpdateTodoList is false", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowUpdateTodoList: false,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "updateTodoList" }),
			})

			expect(result.decision).toBe("ask")
		})
	})

	describe("read-only tools (excluding codebaseSearch)", () => {
		it("should approve readFile when alwaysAllowReadOnly is true", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowReadOnly: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "readFile" }),
			})

			expect(result.decision).toBe("approve")
		})

		it("should approve searchFiles when alwaysAllowReadOnly is true", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowReadOnly: true,
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "searchFiles" }),
			})

			expect(result.decision).toBe("approve")
		})

		it("should NOT approve codebaseSearch with alwaysAllowReadOnly alone", async () => {
			const state = {
				autoApprovalEnabled: true,
				alwaysAllowReadOnly: true,
				alwaysAllowCodebaseSearch: false, // explicitly disabled
			}

			const result = await checkAutoApproval({
				state,
				ask: "tool",
				text: JSON.stringify({ tool: "codebaseSearch" }),
			})

			expect(result.decision).toBe("ask")
		})
	})
})
